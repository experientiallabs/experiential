import { Check, ChevronDown, LoaderCircle, Terminal, X } from "lucide-react";
import type { DesktopModel, Turn } from "../../shared.js";
import { turnView } from "../events.js";
import { Markdown } from "./Markdown.js";
import { BrandMark } from "./BrandMark.js";
import { requestTarget } from "./Connectors.js";
import { Button, Card, CardActions, Credits } from "../ui/index.js";
import { replySegments } from "../crew/chat/message-model.js";
import { TurnEnding } from "../crew/chat/ending/TurnEnding.js";
import { t } from "../crew/locales/use-locale.js";
import { toolPhrase } from "../crew/tool-phrase.js";

/**
 * One turn of the classic conversation. Its ending (stopped, failed with Retry, cut short) is Crew's
 * `TurnEnding`, and what it cost shows beside the model's name on hover only, as in Crew.
 */
/** A file tool's path (read, write, edit and Claude Code's own names), for `openPath`. */
const FILE_TOOLS = /^(read|write|edit|multiedit|notebookedit|ls)$/i;
function filePathOf(name: string, args: Record<string, unknown>): string | null {
  if (!FILE_TOOLS.test(name)) return null;
  const value = args.path ?? args.file_path ?? args.notebook_path;
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

export function TurnView({ turn, running, awaitingApproval = false, answer, modelName = (id) => id, latest, models, retry, switchModel, openCredits, openPath, filePath = (path) => path }: {
  turn: Turn; running: boolean; awaitingApproval?: boolean; answer: (value: string) => void; modelName?: (id: string) => string;
  /** The conversation's latest turn, with nothing running: its ending offers Retry. */
  latest: boolean; models: DesktopModel[]; retry(): void; switchModel(model: string): void; openCredits(): void;
  /** Makes a file tool's path a button that opens the file (a cloud session's Files), with the path `filePath` gives. */
  openPath?(path: string): void;
  /** The path `openPath` takes for a tool's path, or null when it cannot be opened (outside the workspace). */
  filePath?(path: string): string | null;
}) {
  const view = turnView(turn.events);
  // The reply split where the person steered the running turn, as Crew's transcript shows it.
  const segments = replySegments(turn.events);
  return <article className="group space-y-7" data-testid="turn">
    {turn.loadError && <p role="alert" className="text-sm text-muted">{turn.loadError}</p>}
    {/* A retried turn answers the same message again: the failed turn above already shows it. */}
    {view.prompt && !turn.retryOf && <div className="flex justify-end"><div className="max-w-[90%] whitespace-pre-wrap rounded-surface bg-surface-subtle px-4 py-2.5 text-chat">{view.prompt}</div></div>}
    <div className="space-y-4">
      <div className="flex items-center gap-2 text-xs text-muted"><BrandMark className="h-4 w-4" /><span title={view.model}>{view.model ? modelName(view.model) : view.model}</span>{running && <LoaderCircle size={13} className="animate-spin" />}
        {/* What the reply cost, beside the model's name on hover only; the account row's card keeps the running total. */}
        {!running && view.cost > 0 && <span className="opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100"><Credits usd={view.cost} /></span>}</div>
      {view.todos.length > 0 && <Card padding="compact">{view.todos.map((todo, index) => <div className="flex items-center gap-2 py-1" key={index}>{todo.status === "completed" ? <Check size={14} /> : <span className="h-3.5 w-3.5 rounded-full border border-line-strong" />}<span className={todo.status === "completed" ? "text-muted" : ""}>{todo.content}</span></div>)}</Card>}
      {view.thinking && <details className="text-sm text-muted"><summary>{t("classic.turn.reasoning")}</summary><div className="mt-2 whitespace-pre-wrap leading-6">{view.thinking}</div></details>}
      {view.tools.length > 0 && <Card padding="flush"><details open={running}>
        <summary className="flex cursor-pointer items-center gap-2 px-4 py-3 text-sm text-muted"><Terminal size={15} />{awaitingApproval ? t("classic.turn.waitingApproval") : running ? t("classic.turn.working") : t("classic.turn.done")}<span className="ms-auto text-xs">{t("classic.turn.steps", { count: view.tools.length })}</span><ChevronDown size={14} /></summary>
        <div className="px-4 pb-2">{view.tools.map(([id, tool]) => <details key={id} className="py-2">
          <summary className="flex cursor-pointer items-center gap-2 text-sm">{tool.error ? <X size={14} className="text-danger" /> : tool.done ? <Check size={14} /> : <LoaderCircle size={14} className={running && !awaitingApproval ? "animate-spin" : ""} />}<span className="shrink-0" title={tool.name}>{toolPhrase(t, tool.name, {}, tool.done || tool.error ? "past" : "now")}</span>{(() => {
            const raw = openPath && tool.done && !tool.error ? filePathOf(tool.name, tool.args) : null;
            const file = raw ? filePath(raw) : null;
            if (file) return <button type="button" className="tool-step-target tool-step-file" title={file} onClick={(event) => { event.preventDefault(); openPath!(file); }}>{raw}</button>;
            const target = requestTarget(tool.args); return target && <span className="tool-step-target" title={target}>{target}</span>;
          })()}</summary>
          <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-all rounded-control bg-surface p-3 text-xs">{JSON.stringify(tool.args, null, 2)}</pre>
          {tool.output && <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-all text-xs text-muted">{tool.output}</pre>}
        </details>)}</div>
      </details></Card>}
      {segments.map((segment, index) => segment.kind === "steer"
        ? <div key={`steer-${index}`} className="flex flex-col items-end" data-testid="steered-message">
          <div className="max-w-[90%] whitespace-pre-wrap rounded-surface bg-surface-subtle px-4 py-2.5 text-chat">{segment.text}</div>
          <p className="mt-1 text-xs text-muted">{t("chatui.message.sentMidTurn")}</p>
        </div>
        : <Markdown key={`text-${index}`} content={segment.text} />)}
      {!view.text && running && !view.tools.length && <p className="text-sm text-muted">{t("classic.turn.thinking")}</p>}
      {view.question && <Card><p>{view.question.question}</p><CardActions>{view.question.options.map((option) => <Button variant="ghost" size="sm" disabled={running} key={option} onClick={() => answer(option)}>{option}</Button>)}</CardActions></Card>}
      {!running && <TurnEnding turn={turn} latest={latest} laterMessages={false} speakerName="Exp Desktop" models={models} retry={retry} switchModel={switchModel} openCredits={openCredits} />}
    </div>
  </article>;
}
