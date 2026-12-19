import { Check, ChevronDown, LoaderCircle, Terminal, X } from "lucide-react";
import type { Turn } from "../../shared.js";
import { turnView } from "../events.js";
import { Markdown } from "./Markdown.js";
import { BrandMark } from "./BrandMark.js";
import { requestTarget } from "./Connectors.js";
import { creditsFromUsd, creditsLabel as uiCreditsLabel } from "../ui/index.js";
import { replySegments } from "../crew/chat/message-model.js";
import { t } from "../crew/locales/use-locale.js";
import { toolPhrase } from "../crew/tool-phrase.js";

/** 1 credit = 1 cent, the unit the platform shows customers; never dollars. */
export function creditsLabel(costUsd: number): string { return uiCreditsLabel(creditsFromUsd(costUsd)); }

export function TurnView({ turn, running, awaitingApproval = false, answer, modelName = (id) => id }: {
  turn: Turn; running: boolean; awaitingApproval?: boolean; answer: (value: string) => void; modelName?: (id: string) => string;
}) {
  const view = turnView(turn.events);
  // The reply split where the person steered the running turn, as Crew's transcript shows it.
  const segments = replySegments(turn.events);
  return <article className="group space-y-7" data-testid="turn">
    {turn.loadError && <p role="alert" className="text-sm text-muted">{turn.loadError}</p>}
    {view.prompt && <div className="flex justify-end"><div className="max-w-[90%] whitespace-pre-wrap rounded-[16px] bg-surface-subtle px-5 py-3.5 text-[15px] leading-6">{view.prompt}</div></div>}
    <div className="space-y-4">
      <div className="flex items-center gap-2 text-xs text-muted"><BrandMark className="h-4 w-4" /><span title={view.model}>{view.model ? modelName(view.model) : view.model}</span>{running && <LoaderCircle size={13} className="animate-spin" />}</div>
      {view.todos.length > 0 && <div className="rounded-[10px] border border-line p-3 text-sm">{view.todos.map((todo, index) => <div className="flex items-center gap-2 py-1" key={index}>{todo.status === "completed" ? <Check size={14} /> : <span className="h-3.5 w-3.5 rounded-full border border-line-strong" />}<span className={todo.status === "completed" ? "text-muted" : ""}>{todo.content}</span></div>)}</div>}
      {view.thinking && <details className="text-sm text-muted"><summary>Reasoning</summary><div className="mt-2 whitespace-pre-wrap leading-6">{view.thinking}</div></details>}
      {view.tools.length > 0 && <details open={running} className="activity rounded-[10px] border border-line">
        <summary className="flex cursor-pointer items-center gap-2 px-4 py-3 text-sm text-muted"><Terminal size={15} />{awaitingApproval ? "Waiting for your approval" : running ? "Working" : "Work completed"}<span className="ms-auto text-xs">{view.tools.length} {view.tools.length === 1 ? "step" : "steps"}</span><ChevronDown size={14} /></summary>
        <div className="border-t border-line px-4 py-1">{view.tools.map(([id, tool]) => <details key={id} className="border-b border-line py-3 last:border-0">
          <summary className="flex cursor-pointer items-center gap-2 text-sm">{tool.error ? <X size={14} className="text-danger" /> : tool.done ? <Check size={14} /> : <LoaderCircle size={14} className={running && !awaitingApproval ? "animate-spin" : ""} />}<span className="shrink-0" title={tool.name}>{toolPhrase(t, tool.name, {}, tool.done || tool.error ? "past" : "now")}</span>{(() => { const target = requestTarget(tool.args); return target && <span className="tool-step-target" title={target}>{target}</span>; })()}</summary>
          <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-all rounded-[6px] bg-surface-subtle p-3 text-xs">{JSON.stringify(tool.args, null, 2)}</pre>
          {tool.output && <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-all text-xs text-muted">{tool.output}</pre>}
        </details>)}</div>
      </details>}
      {segments.map((segment, index) => segment.kind === "steer"
        ? <div key={`steer-${index}`} className="flex flex-col items-end" data-testid="steered-message">
          <div className="max-w-[90%] whitespace-pre-wrap rounded-[10px] bg-surface-subtle px-4 py-2.5 text-[15px] leading-6">{segment.text}</div>
          <p className="mt-1 text-xs text-muted">{t("chatui.message.sentMidTurn")}</p>
        </div>
        : <Markdown key={`text-${index}`} content={segment.text} />)}
      {!view.text && running && !view.tools.length && <p className="text-sm text-muted">Thinking about your request...</p>}
      {view.question && <div className="rounded-[10px] border border-line p-4"><p>{view.question.question}</p><div className="mt-3 flex flex-wrap gap-2">{view.question.options.map((option) => <button className="button" disabled={running} key={option} onClick={() => answer(option)}>{option}</button>)}</div></div>}
      {view.errors.map((error, index) => <p role="alert" className="text-sm text-danger" key={index}>{error}</p>)}
      {view.status && view.status !== "complete" && <p className="text-sm text-muted">{view.status === "aborted" ? "Stopped. Send a message to continue." : view.status === "interrupted" ? "This run was interrupted. Review its work before continuing." : view.status === "limit" ? "The run reached its limit. Send a message to continue." : "The run ended with an error."}</p>}
      {/* The turn's cost, the same words as Crew's, on hover only: the running total lives in Settings. */}
      {!running && view.cost > 0 && <p className="text-xs text-muted opacity-0 transition-opacity group-hover:opacity-100">{creditsLabel(view.cost)}</p>}
    </div>
  </article>;
}
