import { Check, ChevronDown, LoaderCircle, Square, X } from "lucide-react";
import { useState } from "react";
import { crewAgentName, type CrewBot } from "../../../../shared.js";
import { Markdown } from "../../../components/Markdown.js";
import { BotAvatar } from "../../Avatar.js";
import { delegations, type Delegation } from "../../crew-events.js";
import type { ComposerAddonProps, CrewView } from "../../slots/types.js";
import { chipText, doneWhen, exchangeLine, filesIn, handoffState, type HandoffState } from "./handoff-model.js";

const byAgent = (bots: readonly CrewBot[], agent: string) => bots.find((bot) => crewAgentName(bot) === agent.toLowerCase());
const icon = (state: HandoffState) => state === "working" ? <LoaderCircle size={12} className="animate-spin" />
  : state === "done" ? <Check size={12} /> : state === "waiting" ? <span className="crew-chip-dot" aria-hidden="true" /> : <X size={12} />;

/** One task a lead handed a teammate: who, the status chip, the task, and the teammate's reply. */
function HandoffCard({ item, view, running, conversationId, lead }: { item: Delegation; view: CrewView; running: boolean; conversationId: string; lead?: CrewBot }) {
  const [open, setOpen] = useState(false);
  const teammate = byAgent(view.roster.bots, item.agent);
  const name = teammate?.name ?? item.agent;
  const pending = view.reviews.some((review) => review.conversationId === conversationId);
  const state = handoffState(item, running, pending);
  const criteria = doneWhen(item.task);
  const files = filesIn(item.answer);
  const answer = item.answer.trim() === "(no answer)" ? "" : item.answer;
  return <section className="crew-handoff" data-status={item.status} data-state={state} aria-label={`Handed to ${name}`}>
    <div className="flex items-center gap-2 text-[13px]">
      {teammate ? <BotAvatar bot={teammate} size={22} state={state === "working" ? "working" : undefined} /> : null}
      <strong>{name}</strong>
      {teammate?.role && <span className="text-xs text-muted">{teammate.role}</span>}
      <span className="crew-chip ml-auto" data-state={state}>{icon(state)}{chipText(state, item.problem)}</span>
    </div>
    <p className="crew-handoff-task" data-open={open ? "" : undefined} title={item.task}>{item.task.replace(/^\s*done when:.*$/im, "").trim()}</p>
    {criteria && <p className="text-[11px] text-muted">Done when: {criteria}</p>}
    {answer && <div className={`text-sm ${open ? "" : "crew-handoff-clip"}`}><Markdown content={answer} /></div>}
    {files.length > 0 && <p className="text-[11px] text-muted">Files: {files.join(", ")}</p>}
    {state === "stopped" && <p className="text-[11px] text-muted">Stopped here: {name} had not finished. Send a message to pick it up again.</p>}
    {(item.answer.length > 400 || item.task.length > 200) && <button type="button" className="crew-room-link -ml-2 mt-1 inline-flex items-center gap-1" aria-expanded={open} onClick={() => setOpen(!open)}>
      {open ? `Back to ${lead?.name ?? "the lead"}` : `Open the exchange with ${name}`}<ChevronDown size={12} className={open ? "rotate-180" : ""} />
    </button>}
  </section>;
}

/** The subagent tool, drawn as one card per task it handed out. */
export function SubagentCards({ toolId, turn, running, view }: { toolId: string; turn: { id: string; events: Parameters<typeof delegations>[0] }; running: boolean; view: CrewView }) {
  const items = delegations(turn.events).filter((item) => item.callId === toolId);
  const conversationId = view.conversationId ?? "";
  const lead = view.roster.bots.find((bot) => bot.id === view.channel?.leadId);
  return <>{items.map((item, index) => <HandoffCard key={`${toolId}-${index}`} item={item} view={view} running={running} conversationId={conversationId} lead={lead} />)}</>;
}

/** A hand_off tool call (a bot handing work to a bot in another department), or its refusal. */
export function HandoffResult({ args, output, done, error, view }: { args: Record<string, unknown>; output: string; done: boolean; error: boolean; view: CrewView }) {
  const target = typeof args.bot === "string" ? view.roster.bots.find((bot) => bot.id === args.bot || bot.name.toLowerCase() === String(args.bot).toLowerCase()) : undefined;
  const refused = error || /^couldn't reach/i.test(output.trim());
  const name = target?.name ?? (typeof args.bot === "string" ? args.bot : "a bot");
  return <section className="crew-handoff" data-state={refused ? "failed" : done ? "done" : "working"} aria-label={refused ? `Couldn't reach ${name}` : `Handed to ${name}`}>
    <div className="flex items-center gap-2 text-[13px]">
      {target && <BotAvatar bot={target} size={22} />}
      <strong>{refused ? `Couldn't reach ${name}` : `Handed to ${name}`}</strong>
      <span className="crew-chip ml-auto" data-state={refused ? "failed" : done ? "done" : "working"}>{refused ? <X size={12} /> : done ? <Check size={12} /> : <LoaderCircle size={12} className="animate-spin" />}{refused ? "refused" : done ? "sent" : "sending"}</span>
    </div>
    {output && <p className="crew-handoff-task">{refused ? output.replace(/^couldn't reach[^.:]*[.:]\s*/i, "") || output : output}</p>}
  </section>;
}

/** Above the message box while the open chat's lead waits on a teammate: who is doing what, with Stop. */
export function ExchangeLine({ view }: ComposerAddonProps) {
  const id = view.conversationId;
  const run = view.state.active.find((entry) => entry.conversationId === id);
  const turn = run ? view.turns.find((entry) => entry.id === run.runId) : undefined;
  if (!id || !turn) return null;
  const items = delegations(turn.events);
  const item = items.find((entry) => entry.status === "working") ?? items.at(-1);
  if (!item) return null;
  const lead = view.roster.bots.find((bot) => bot.id === (view.bot?.id ?? view.channel?.leadId))?.name ?? "The lead";
  const teammate = byAgent(view.roster.bots, item.agent)?.name ?? item.agent;
  return <div className="crew-exchange-line" role="status">
    {item.status === "working" ? <LoaderCircle size={12} className="animate-spin" /> : item.status === "done" ? <Check size={12} /> : <X size={12} />}
    <span className="min-w-0 flex-1 truncate">{exchangeLine(lead, teammate, item, turn.events)}</span>
    {item.status === "working" && <button type="button" className="crew-room-link inline-flex items-center gap-1" onClick={() => void window.desktop.stop(id).catch((error: Error) => view.report(error.message))}>
      <Square size={10} className="fill-current" />Stop</button>}
  </div>;
}
