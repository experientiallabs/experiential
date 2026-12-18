import { useState } from "react";
import { Check, LoaderCircle, MonitorUp, X } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { turnView, type ToolView } from "../../events.js";
import { useT } from "../locales/use-locale.js";
import { computerApi, frameIdsIn, screenOverlay, useFrameUrl } from "./state.js";

const REPLAYABLE = new Set(["computer_click", "computer_move", "computer_drag", "computer_scroll", "computer_type", "computer_key", "computer_open_app", "computer_open_url", "computer_wait"]);

/** Saves the turn's computer actions as a named routine, keyed on the request, to run again without the model. */
function SaveSteps({ botId, tools, request }: { botId: string; tools: ToolView[]; request: string }) {
  const t = useT();
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState("");
  const [state, setState] = useState<{ saved?: string; problem?: string }>({});
  if (state.saved) return <SavedChip id={state.saved} kind="saved" />;
  if (!naming) return <div className="screen-steps-foot"><button type="button" className="screen-link" onClick={() => setNaming(true)}>Save these steps</button></div>;
  async function save() {
    try {
      const entry = await computerApi.saveSteps(botId, name, tools.map((tool) => ({ tool: tool.name, args: tool.args, failed: tool.error || !tool.done })), request);
      setState({ saved: entry.id });
    } catch (error) { setState({ problem: (error as Error).message }); }
  }
  return <form className="screen-steps-foot" onSubmit={(event) => { event.preventDefault(); void save(); }}>
    <input aria-label="Name for these steps" placeholder={t("screen.steps.namePlaceholder")} value={name} autoFocus onChange={(event) => setName(event.target.value)}
      onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); setNaming(false); } }} />
    <button type="submit" className="button" disabled={!name.trim()}>Save</button>
    {state.problem && <span role="alert" className="text-danger">{state.problem}</span>}
  </form>;
}

/**
 * Under a turn whose steps were saved or repeated: "Saved these steps · next time no AI" or
 * "Repeated saved steps · no AI", with Forget (the steps are deleted; the bot works it out next time).
 */
export function SavedChip({ id, kind }: { id: string | null; kind: "saved" | "repeated" }) {
  const t = useT();
  const [state, setState] = useState<"idle" | "forgetting" | "forgotten" | "failed">("idle");
  async function forget() {
    if (!id) return;
    setState("forgetting");
    try { await computerApi.removeSteps(id); setState("forgotten"); } catch { setState("failed"); }
  }
  return <p className="screen-steps-foot screen-steps-chip" role="status">
    <span className="min-w-0 flex-1 truncate">{t(kind === "saved" ? "screen.steps.saved" : "screen.steps.repeated")}</span>
    {state === "forgotten" ? <span className="text-muted">{t("screen.steps.forgotten")}</span>
      : id && <button type="button" className="screen-link" disabled={state === "forgetting"} onClick={() => void forget()}>{t("screen.steps.forget")}</button>}
    {state === "failed" && <span role="alert" className="basis-full text-danger">{t("screen.steps.forgetFailed")}</span>}
  </p>;
}

/** The person's message of a turn. */
const promptOf = (turn: Turn) => { const start = turn.events.find((event) => event.type === "run_start"); return start?.type === "run_start" ? start.prompt : ""; };

/** Every tool the strip folds into one card per turn. */
export const COMPUTER_TOOLS = ["computer_screenshot", "computer_click", "computer_move", "computer_drag", "computer_scroll", "computer_type",
  "computer_key", "computer_open_app", "computer_open_url", "computer_wait", "computer_view_frame", "request_hand_off", "sandbox_exec"] as const;
const labels: Record<string, string> = {
  computer_screenshot: "Looked at the screen", computer_click: "Clicked", computer_move: "Pointed at", computer_drag: "Dragged", computer_scroll: "Scrolled",
  computer_type: "Typed into", computer_key: "Pressed", computer_open_app: "Opened", computer_open_url: "Opened", computer_wait: "Waited",
  computer_view_frame: "Looked at your picture", request_hand_off: "Asked you to take over", sandbox_exec: "Ran in the sandbox",
};

/** A plain step label from a computer tool call: "Clicked Send button in Mail". */
export function stepLabel(tool: ToolView): string {
  const verb = labels[tool.name] ?? tool.name;
  const args = tool.args;
  const subject = typeof args.target === "string" ? args.target : tool.name === "computer_key" ? args.keys
    : tool.name === "computer_open_app" ? args.name : tool.name === "computer_open_url" ? args.url
    : tool.name === "computer_type" && typeof args.text === "string" ? `"${args.text.length > 40 ? `${args.text.slice(0, 40)}...` : args.text}"`
    : tool.name === "request_hand_off" ? args.reason : tool.name === "sandbox_exec" ? args.command : undefined;
  if (typeof subject !== "string" || !subject) return verb;
  return tool.name === "request_hand_off" || tool.name === "sandbox_exec" ? `${verb}: ${subject}` : `${verb} ${subject}`;
}

function Step({ conversationId, tool, running, ids }: { conversationId: string; tool: ToolView; running: boolean; ids: string[] }) {
  const frameId = frameIdsIn(tool.output).at(-1) ?? null;
  const url = useFrameUrl(conversationId, frameId);
  const label = stepLabel(tool);
  return <li className="screen-step" data-error={tool.error || undefined}>
    {frameId ? <button type="button" className="screen-step-thumb" aria-label={`Open picture: ${label}`} onClick={() => screenOverlay.open({ kind: "frames", conversationId, frameId, ids })}>
      {url ? <img src={url} alt="" /> : null}
    </button> : <span className="screen-step-thumb" aria-hidden><MonitorUp size={14} /></span>}
    <span className="min-w-0 flex-1">
      <span className="block truncate text-[12px]" title={label}>{label}</span>
      {tool.error && <span className="block truncate text-[11px] text-danger" title={tool.output}>{tool.output || "Failed"}</span>}
    </span>
    {tool.error ? <X size={13} className="text-danger" aria-label="Failed" /> : tool.done ? <Check size={13} className="text-muted" aria-label="Done" />
      : <LoaderCircle size={13} className={running ? "animate-spin text-muted" : "text-muted"} aria-label={running ? "Working" : "Stopped"} />}
  </li>;
}

/**
 * The computer steps of one turn as one card: each step with its picture, newest last. The card is
 * drawn at the turn's first computer tool; the others draw nothing.
 */
export function FrameStrip({ toolId, turn, running, conversationId, botId }: { toolId: string; turn: Turn; running: boolean; conversationId: string | null; botId?: string }) {
  const steps = turnView(turn.events).tools.filter(([, tool]) => (COMPUTER_TOOLS as readonly string[]).includes(tool.name));
  if (!conversationId || steps[0]?.[0] !== toolId) return null;
  const ids = steps.flatMap(([, tool]) => frameIdsIn(tool.output));
  return <section className="screen-steps" aria-label="Computer steps">
    <ol>{steps.map(([id, tool]) => <Step key={id} conversationId={conversationId} tool={tool} running={running} ids={ids} />)}</ol>
    {!running && botId && steps.some(([, tool]) => REPLAYABLE.has(tool.name) && tool.done && !tool.error) && <SaveSteps key={turn.id} botId={botId} tools={steps.map(([, tool]) => tool)} request={promptOf(turn)} />}
  </section>;
}
