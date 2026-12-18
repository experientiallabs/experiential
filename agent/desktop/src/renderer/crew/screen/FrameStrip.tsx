import { useState } from "react";
import { Check, LoaderCircle, MonitorUp, X } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { turnView, type ToolView } from "../../events.js";
import { computerApi, frameIdsIn, screenOverlay, useFrameUrl } from "./state.js";

const REPLAYABLE = new Set(["computer_click", "computer_move", "computer_drag", "computer_scroll", "computer_type", "computer_key", "computer_open_app", "computer_open_url", "computer_wait"]);

/** Saves the turn's computer actions as a named routine to run again without the model. */
function SaveSteps({ botId, tools }: { botId: string; tools: ToolView[] }) {
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState("");
  const [state, setState] = useState<{ saved?: string; problem?: string }>({});
  if (state.saved) return <p className="screen-steps-foot text-muted">Saved as "{state.saved}"</p>;
  if (!naming) return <div className="screen-steps-foot"><button type="button" className="screen-link" onClick={() => setNaming(true)}>Save these steps</button></div>;
  async function save() {
    try {
      await computerApi.saveSteps(botId, name, tools.map((tool) => ({ tool: tool.name, args: tool.args, failed: tool.error || !tool.done })));
      setState({ saved: name.trim() });
    } catch (error) { setState({ problem: (error as Error).message }); }
  }
  return <form className="screen-steps-foot" onSubmit={(event) => { event.preventDefault(); void save(); }}>
    <input aria-label="Name for these steps" placeholder="Name, such as Send the weekly report" value={name} autoFocus onChange={(event) => setName(event.target.value)}
      onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); setNaming(false); } }} />
    <button type="submit" className="button" disabled={!name.trim()}>Save</button>
    {state.problem && <span role="alert" className="text-danger">{state.problem}</span>}
  </form>;
}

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
    {!running && botId && steps.some(([, tool]) => REPLAYABLE.has(tool.name) && tool.done && !tool.error) && <SaveSteps key={turn.id} botId={botId} tools={steps.map(([, tool]) => tool)} />}
  </section>;
}
