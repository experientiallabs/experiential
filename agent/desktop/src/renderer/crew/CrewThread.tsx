import { Fragment } from "react";
import { Check, ChevronDown, LoaderCircle, Wrench, X } from "lucide-react";
import { crewAgentName, type CrewBot, type Turn } from "../../shared.js";
import { turnView } from "../events.js";
import { Markdown } from "../components/Markdown.js";
import { BotAvatar } from "./Avatar.js";
import { delegations, type Delegation } from "./crew-events.js";
import { useModelName } from "../components/ModelPicker.js";
import { creditsLabel } from "../components/TurnView.js";
import { messageRenderers } from "./slots/messages.js";
import { turnDecorations } from "./slots/turns.js";
import { useCrewView } from "./view.js";

const time = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });

function Handoff({ item, teammate, running }: { item: Delegation; teammate: CrewBot | undefined; running: boolean }) {
  const name = teammate?.name ?? item.agent;
  const label = item.status === "working" ? (running ? "working" : "stopped") : item.status === "done" ? "done" : "could not finish";
  return <section className="crew-handoff" data-status={item.status} aria-label={`Handed to ${name}`}>
    <div className="flex items-center gap-2 text-[13px]">
      {teammate ? <BotAvatar bot={teammate} size={22} state={item.status === "working" && running ? "working" : undefined} /> : null}
      <strong>{name}</strong>
      {teammate?.role && <span className="text-xs text-muted">{teammate.role}</span>}
      <span className={`ml-auto flex items-center gap-1 text-xs ${item.status === "failed" ? "text-danger" : "text-muted"}`}>
        {item.status === "working" && running ? <LoaderCircle size={12} className="animate-spin" /> : item.status === "done" ? <Check size={12} /> : <X size={12} />}
        {label}
      </span>
    </div>
    <p className="crew-handoff-task" title={item.task}>{item.task}</p>
    {item.answer && <div className="text-sm"><Markdown content={item.answer} /></div>}
    {item.problem && <p role="alert" className="text-xs text-danger">{item.problem}</p>}
  </section>;
}

/** One exchange: the user's message, then the bot's work and reply. */
export function CrewTurn({ turn, speaker, bots, running, answer }: {
  turn: Turn; speaker: CrewBot | undefined; bots: CrewBot[]; running: boolean; answer: (value: string) => void;
}) {
  const modelName = useModelName();
  const crew = useCrewView();
  const view = turnView(turn.events);
  // A feature that draws the subagent tool (richer hand-off cards) replaces the built-in ones.
  const handoffs = messageRenderers.entries().some((entry) => "tool" in entry && entry.tool === "subagent") ? [] : delegations(turn.events);
  // Features draw their own tools as cards in the transcript, and cards for events of a kind.
  const renderers = messageRenderers.entries();
  const toolCard = (name: string) => renderers.find((entry) => "tool" in entry && entry.tool === name);
  const cards = view.tools.flatMap(([id, tool]) => {
    const entry = toolCard(tool.name);
    return entry && "tool" in entry ? [<Fragment key={`tool-${id}`}>{entry.render({ tool, toolId: id, turn, running, view: crew })}</Fragment>] : [];
  });
  const eventCards = turn.events.flatMap((event) => renderers.flatMap((entry) => "event" in entry && entry.event === event.type
    ? [<Fragment key={`event-${entry.id}-${event.seq}`}>{entry.render({ event, turn, running, view: crew })}</Fragment>] : []));
  const tools = view.tools.filter(([, tool]) => tool.name !== "subagent" && !toolCard(tool.name));
  const startedAt = turn.events[0]?.ts;
  const byAgent = new Map(bots.map((bot) => [crewAgentName(bot), bot]));
  // Features mark a turn: rows above and below it, a prompt no person typed, a control block in the text.
  const marks = turnDecorations.entries(), props = { turn, running, view: crew };
  const hidePrompt = marks.some((mark) => mark.hidePrompt?.(props));
  const text = marks.reduce((current, mark) => mark.text ? mark.text(current, props) : current, view.text);
  return <article className="space-y-5" data-testid="turn">
    {turn.loadError && <p role="alert" className="text-sm text-muted">{turn.loadError}</p>}
    {marks.map((mark) => mark.above ? <Fragment key={`above-${mark.id}`}>{mark.above(props)}</Fragment> : null)}
    {view.prompt && !hidePrompt && <div className="crew-user-bubble">{view.prompt}</div>}
    <div className="crew-message">
      {speaker ? <BotAvatar bot={speaker} size={34} state={running ? "working" : undefined} /> : <span className="w-[34px]" />}
      <div className="crew-message-body">
        <div className="crew-message-head">
          <strong>{speaker?.name ?? "Bot"}</strong>
          {startedAt && <span>{time.format(startedAt)}</span>}
          {view.model && <span title={view.model}>{modelName(view.model)}</span>}
          {running && <LoaderCircle size={12} className="animate-spin text-muted" aria-label="Working" />}
        </div>
        {view.todos.length > 0 && <div className="crew-activity p-3 text-sm">{view.todos.map((todo, index) => <div className="flex items-center gap-2 py-0.5" key={index}>
          {todo.status === "completed" ? <Check size={13} /> : <span className="h-3 w-3 rounded-full border border-line-strong" />}
          <span className={todo.status === "completed" ? "text-muted" : ""}>{todo.content}</span>
        </div>)}</div>}
        {tools.length > 0 && <details className="crew-activity" open={running}>
          <summary><Wrench size={13} />{running ? "Working" : "Work completed"}<span className="ml-auto">{tools.length} {tools.length === 1 ? "step" : "steps"}</span><ChevronDown size={13} /></summary>
          <div className="crew-activity-list">{tools.map(([id, tool]) => <details key={id}>
            <summary className="flex cursor-pointer items-center gap-2 text-xs">{tool.error ? <X size={13} className="text-danger" /> : tool.done ? <Check size={13} /> : <LoaderCircle size={13} className={running ? "animate-spin" : ""} />}<span>{tool.name}</span></summary>
            <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-all font-mono text-[11px]">{JSON.stringify(tool.args, null, 2)}</pre>
            {tool.output && <pre className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap break-all text-[11px] text-muted">{tool.output}</pre>}
          </details>)}</div>
        </details>}
        {cards}
        {eventCards}
        {handoffs.map((item, index) => <Handoff key={`${item.callId}-${index}`} item={item} teammate={byAgent.get(item.agent.toLowerCase())} running={running} />)}
        {text && <Markdown content={text} />}
        {!text && running && !tools.length && !handoffs.length && <p className="text-sm text-muted">Thinking...</p>}
        {view.question && <div className="crew-activity p-3"><p className="text-sm">{view.question.question}</p><div className="mt-3 flex flex-wrap gap-2">{view.question.options.map((option) => <button className="button" disabled={running} key={option} onClick={() => answer(option)}>{option}</button>)}</div></div>}
        {view.errors.map((error, index) => <p role="alert" className="text-sm text-danger" key={index}>{error}</p>)}
        {view.status && view.status !== "complete" && <p className="text-sm text-muted">{view.status === "aborted" ? "Stopped. Send a message to continue." : view.status === "interrupted" ? "This run was interrupted. Review its work before continuing." : view.status === "limit" ? "The run reached its limit. Send a message to continue." : "The run ended with an error."}</p>}
        {!running && view.cost > 0 && <p className="mt-1 text-[11px] text-muted" title={`$${view.cost.toFixed(4)}`}>Used {creditsLabel(view.cost)}</p>}
      </div>
    </div>
    {marks.map((mark) => mark.below ? <Fragment key={`below-${mark.id}`}>{mark.below(props)}</Fragment> : null)}
  </article>;
}
