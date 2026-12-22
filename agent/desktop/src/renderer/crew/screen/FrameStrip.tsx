import { useState, useSyncExternalStore } from "react";
import { Check, LoaderCircle, X } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { turnView, type ToolView } from "../../events.js";
import { t, useT } from "../locales/use-locale.js";
import { computerApi, frameIdsIn, savedStepsOn, screenOverlay, useFrameUrl } from "./state.js";
import { Button, Card } from "../../ui/index.js";
import { CardLink } from "../chat/cards/CardLink.js";
import { refreshMessageMenus } from "../slots/message-menu.js";

const REPLAYABLE = new Set(["computer_click", "computer_move", "computer_drag", "computer_scroll", "computer_type", "computer_key", "computer_open_app", "computer_open_url", "computer_wait"]);

/**
 * "Save these steps" is an entry of the reply's menu (no button waiting under every run). Choosing it
 * opens the name field in that turn's steps card; a save leaves the "Saved these steps" line.
 */
const stepsSave = { naming: new Set<string>(), saved: new Map<string, string>(), version: 0, listeners: new Set<() => void>() };
function changed() { stepsSave.version += 1; for (const listener of stepsSave.listeners) listener(); refreshMessageMenus(); }
const subscribe = (listener: () => void) => { stepsSave.listeners.add(listener); return () => { stepsSave.listeners.delete(listener); }; };
function useStepsSave(turnId: string): { naming: boolean; saved: string | undefined } {
  useSyncExternalStore(subscribe, () => stepsSave.version);
  return { naming: stepsSave.naming.has(turnId), saved: stepsSave.saved.get(turnId) };
}
/** Opens the name field of a turn's steps card (the reply menu's "Save these steps"). */
export function startSavingSteps(turnId: string) { stepsSave.naming.add(turnId); changed(); }
/** The computer actions of a turn that can run again without the model; empty when none can. */
export function replayableSteps(turn: Turn): ToolView[] {
  const steps = turnView(turn.events).tools.map(([, tool]) => tool).filter((tool) => (COMPUTER_TOOLS as readonly string[]).includes(tool.name));
  return steps.some((tool) => REPLAYABLE.has(tool.name) && tool.done && !tool.error) ? steps : [];
}
/** Whether the reply menu offers "Save these steps": repeating saved steps is on, and a finished turn has replayable steps not saved yet. */
export function canSaveSteps(turn: Turn, running: boolean): boolean {
  return savedStepsOn() && !running && !stepsSave.saved.has(turn.id) && replayableSteps(turn).length > 0;
}

/** Saves the turn's computer actions as a named routine, keyed on the request, to run again without the model. */
function SaveSteps({ botId, turnId, tools, request }: { botId: string; turnId: string; tools: ToolView[]; request: string }) {
  const t = useT();
  const { naming, saved } = useStepsSave(turnId);
  const [name, setName] = useState("");
  const [problem, setProblem] = useState("");
  if (saved) return <SavedChip id={saved} kind="saved" />;
  if (!naming) return null;
  const close = () => { stepsSave.naming.delete(turnId); changed(); };
  async function save() {
    try {
      const entry = await computerApi.saveSteps(botId, name, tools.map((tool) => ({ tool: tool.name, args: tool.args, failed: tool.error || !tool.done })), request);
      stepsSave.naming.delete(turnId); stepsSave.saved.set(turnId, entry.id); changed();
    } catch (error) { setProblem((error as Error).message); }
  }
  return <form className="screen-steps-foot" onSubmit={(event) => { event.preventDefault(); void save(); }}>
    <input aria-label={t("browser.screen.frames.nameLabel")} placeholder={t("browser.screen.frames.namePlaceholder")} value={name} autoFocus onChange={(event) => setName(event.target.value)}
      onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); close(); } }} />
    <Button type="button" size="sm" variant="ghost" onClick={close}>{t("common.cancel")}</Button>
    <Button type="submit" size="sm" variant="primary" disabled={!name.trim()}>{t("common.save")}</Button>
    {problem && <span role="alert" className="text-danger">{problem}</span>}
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
      : id && <CardLink disabled={state === "forgetting"} onClick={() => void forget()}>{t("screen.steps.forget")}</CardLink>}
    {state === "failed" && <span role="alert" className="basis-full text-danger">{t("screen.steps.forgetFailed")}</span>}
  </p>;
}

/** The person's message of a turn. */
const promptOf = (turn: Turn) => { const start = turn.events.find((event) => event.type === "run_start"); return start?.type === "run_start" ? start.prompt : ""; };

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

/** The status of one step at the start of its row: done, failed, working, or stopped. */
export function StepStatus({ tool, running }: { tool: Pick<ToolView, "done" | "error">; running: boolean }) {
  const t = useT();
  return <span className="screen-step-status">
    {tool.error ? <X size={14} className="text-danger" aria-label={t("browser.step.failed")} /> : tool.done ? <Check size={14} className="text-muted" aria-label={t("browser.step.done")} />
      : <LoaderCircle size={14} className={running ? "animate-spin text-muted" : "text-muted"} aria-label={running ? t("browser.step.working") : t("browser.step.stopped")} />}
  </span>;
}

function Step({ conversationId, tool, running, ids }: { conversationId: string; tool: ToolView; running: boolean; ids: string[] }) {
  const t = useT();
  const frameId = frameIdsIn(tool.output).at(-1) ?? null;
  const url = useFrameUrl(conversationId, frameId);
  const label = stepLabel(tool);
  return <li className="screen-step" data-error={(tool.error && tool.name !== "request_hand_off") || undefined}>
    {/* Asking you to take over is a wait, never a failure: an unanswered or skipped hand-off shows no red mark. */}
    <StepStatus tool={tool.name === "request_hand_off" && tool.error ? { done: true, error: false } : tool} running={running && !tool.done} />
    <span className="min-w-0 flex-1 truncate" title={label}>{label}</span>
    {frameId && url && <button type="button" className="screen-step-thumb" aria-label={t("browser.step.openPicture", { label })} onClick={() => screenOverlay.open({ kind: "frames", conversationId, frameId, ids })}>
      <img src={url} alt="" />
    </button>}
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
  return <Card padding="compact" className="screen-steps" aria-label={t("browser.screen.frames.steps")}>
    <ol>{steps.map(([id, tool]) => <Step key={id} conversationId={conversationId} tool={tool} running={running} ids={ids} />)}</ol>
    {!running && botId && <SaveSteps key={turn.id} botId={botId} turnId={turn.id} tools={replayableSteps(turn)} request={promptOf(turn)} />}
  </Card>;
}
