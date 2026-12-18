import { useState } from "react";
import { Check, LoaderCircle, MonitorUp, X } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { turnView, type ToolView } from "../../events.js";
import { t, useT } from "../locales/use-locale.js";
import { computerApi, frameIdsIn, screenOverlay, useFrameUrl } from "./state.js";

const REPLAYABLE = new Set(["computer_click", "computer_move", "computer_drag", "computer_scroll", "computer_type", "computer_key", "computer_open_app", "computer_open_url", "computer_wait"]);

/** Saves the turn's computer actions as a named routine to run again without the model. */
function SaveSteps({ botId, tools }: { botId: string; tools: ToolView[] }) {
  const t = useT();
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState("");
  const [state, setState] = useState<{ saved?: string; problem?: string }>({});
  if (state.saved) return <p className="screen-steps-foot text-muted">{t("browser.screen.frames.saved", { name: state.saved })}</p>;
  if (!naming) return <div className="screen-steps-foot"><button type="button" className="screen-link" onClick={() => setNaming(true)}>{t("browser.screen.frames.save")}</button></div>;
  async function save() {
    try {
      await computerApi.saveSteps(botId, name, tools.map((tool) => ({ tool: tool.name, args: tool.args, failed: tool.error || !tool.done })));
      setState({ saved: name.trim() });
    } catch (error) { setState({ problem: (error as Error).message }); }
  }
  return <form className="screen-steps-foot" onSubmit={(event) => { event.preventDefault(); void save(); }}>
    <input aria-label={t("browser.screen.frames.nameLabel")} placeholder={t("browser.screen.frames.namePlaceholder")} value={name} autoFocus onChange={(event) => setName(event.target.value)}
      onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); setNaming(false); } }} />
    <button type="submit" className="button" disabled={!name.trim()}>{t("common.save")}</button>
    {state.problem && <span role="alert" className="text-danger">{state.problem}</span>}
  </form>;
}

/** Every tool the strip folds into one card per turn. */
export const COMPUTER_TOOLS = ["computer_screenshot", "computer_click", "computer_move", "computer_drag", "computer_scroll", "computer_type",
  "computer_key", "computer_open_app", "computer_open_url", "computer_wait", "computer_view_frame", "request_hand_off", "sandbox_exec"] as const;
/** Each tool's step key: `<key>` alone, `<key>.with` with its subject. */
const stepKeys: Record<string, string> = {
  computer_screenshot: "browser.screen.step.screenshot", computer_click: "browser.screen.step.click", computer_move: "browser.screen.step.move", computer_drag: "browser.screen.step.drag", computer_scroll: "browser.screen.step.scroll",
  computer_type: "browser.screen.step.type", computer_key: "browser.screen.step.key", computer_open_app: "browser.screen.step.openApp", computer_open_url: "browser.screen.step.openApp", computer_wait: "browser.screen.step.wait",
  computer_view_frame: "browser.screen.step.viewFrame", request_hand_off: "browser.screen.step.handOff", sandbox_exec: "browser.screen.step.exec",
};

/** A plain step label from a computer tool call: "Clicked Send button in Mail". */
export function stepLabel(tool: ToolView): string {
  const key = stepKeys[tool.name];
  const args = tool.args;
  const subject = typeof args.target === "string" ? args.target : tool.name === "computer_key" ? args.keys
    : tool.name === "computer_open_app" ? args.name : tool.name === "computer_open_url" ? args.url
    : tool.name === "computer_type" && typeof args.text === "string" ? `"${args.text.length > 40 ? `${args.text.slice(0, 40)}...` : args.text}"`
    : tool.name === "request_hand_off" ? args.reason : tool.name === "sandbox_exec" ? args.command : undefined;
  if (!key) return typeof subject === "string" && subject ? `${tool.name} ${subject}` : tool.name;
  return typeof subject === "string" && subject ? t(`${key}.with`, { subject }) : t(key);
}

function Step({ conversationId, tool, running, ids }: { conversationId: string; tool: ToolView; running: boolean; ids: string[] }) {
  const t = useT();
  const frameId = frameIdsIn(tool.output).at(-1) ?? null;
  const url = useFrameUrl(conversationId, frameId);
  const label = stepLabel(tool);
  return <li className="screen-step" data-error={tool.error || undefined}>
    {frameId ? <button type="button" className="screen-step-thumb" aria-label={t("browser.step.openPicture", { label })} onClick={() => screenOverlay.open({ kind: "frames", conversationId, frameId, ids })}>
      {url ? <img src={url} alt="" /> : null}
    </button> : <span className="screen-step-thumb" aria-hidden><MonitorUp size={14} /></span>}
    <span className="min-w-0 flex-1">
      <span className="block truncate text-[12px]" title={label}>{label}</span>
      {tool.error && <span className="block truncate text-[11px] text-danger" title={tool.output}>{tool.output || t("browser.step.failed")}</span>}
    </span>
    {tool.error ? <X size={13} className="text-danger" aria-label={t("browser.step.failed")} /> : tool.done ? <Check size={13} className="text-muted" aria-label={t("browser.step.done")} />
      : <LoaderCircle size={13} className={running ? "animate-spin text-muted" : "text-muted"} aria-label={running ? t("browser.step.working") : t("browser.step.stopped")} />}
  </li>;
}

/**
 * The computer steps of one turn as one card: each step with its picture, newest last. The card is
 * drawn at the turn's first computer tool; the others draw nothing.
 */
export function FrameStrip({ toolId, turn, running, conversationId, botId }: { toolId: string; turn: Turn; running: boolean; conversationId: string | null; botId?: string }) {
  const t = useT();
  const steps = turnView(turn.events).tools.filter(([, tool]) => (COMPUTER_TOOLS as readonly string[]).includes(tool.name));
  if (!conversationId || steps[0]?.[0] !== toolId) return null;
  const ids = steps.flatMap(([, tool]) => frameIdsIn(tool.output));
  return <section className="screen-steps" aria-label={t("browser.screen.frames.steps")}>
    <ol>{steps.map(([id, tool]) => <Step key={id} conversationId={conversationId} tool={tool} running={running} ids={ids} />)}</ol>
    {!running && botId && steps.some(([, tool]) => REPLAYABLE.has(tool.name) && tool.done && !tool.error) && <SaveSteps key={turn.id} botId={botId} tools={steps.map(([, tool]) => tool)} />}
  </section>;
}
