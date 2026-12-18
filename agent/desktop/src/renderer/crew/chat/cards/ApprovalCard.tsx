import { useState } from "react";
import { Check, ChevronDown, Clock, X } from "lucide-react";
import { toolDisplayName, toolRequestAction } from "../../../../connector-writes.js";
import type { ToolApproval, ToolDecision } from "../../../../shared.js";
import { requestTarget } from "../../../components/Connectors.js";

const localVerbs: Readonly<Record<string, string>> = {
  bash: "run a command", write: "write a file", edit: "edit a file", read: "read a file",
  subagent: "hand tasks to teammates", web_fetch: "open a web page", web_search: "search the web",
  generate_image: "make an image", edit_image: "change an image", generate_video: "make a clip", speak: "make speech", transcribe: "transcribe audio",
};

/** What the bot asks to do, in words that finish "{name} wants to ...". */
export function approvalAction(review: Pick<ToolApproval, "provider" | "providerName" | "tool" | "arguments">): string {
  if (review.provider === "local") return localVerbs[review.tool] ?? `use ${toolDisplayName(review.tool).toLowerCase()}`;
  const action = toolRequestAction({ ...review, account: "" });
  return `${action.charAt(0).toLowerCase()}${action.slice(1)} in ${review.providerName ?? review.provider}`;
}

/** How an approval ended. */
export type ApprovalOutcome = ToolDecision | "expired" | "cancelled";

/** The status line of a resolved approval. */
export function approvalStatusLine(decision: ApprovalOutcome): string {
  switch (decision) {
    case "allow-once": return "Approved once";
    case "allow-chat": return "Approved for this chat";
    case "allow-always": return "Always allowed";
    case "deny": return "Declined";
    case "expired": return "Expired. No answer in time, so it did not run.";
    case "cancelled": return "Cancelled. The turn stopped before an answer.";
  }
}

/** A one-line record of an approval that was answered, for the transcript. */
export function ResolvedApproval({ title, decision }: { title: string; decision: ApprovalOutcome }) {
  const allowed = decision === "allow-once" || decision === "allow-chat" || decision === "allow-always";
  return <div className="crew-card-resolved" data-decision={decision}>
    {allowed ? <Check size={13} aria-hidden /> : decision === "deny" ? <X size={13} aria-hidden /> : <Clock size={13} aria-hidden />}
    <span className="text-ink-soft">{title}</span>
    <span className="text-muted">{approvalStatusLine(decision)}</span>
  </div>;
}

interface SwarmTask { agent?: unknown; name?: unknown; task?: unknown; model?: unknown }

/** The tasks of a `subagent` call, shown before the user approves it. */
export function SwarmPreview({ args }: { args: Record<string, unknown> }) {
  const tasks = Array.isArray(args.tasks) ? args.tasks as SwarmTask[] : [];
  if (!tasks.length) return null;
  const label = (task: SwarmTask, index: number) => [task.agent, task.name].find((value): value is string => typeof value === "string" && value.trim() !== "") ?? `Task ${index + 1}`;
  return <div className="crew-card-swarm">
    <p className="crew-card-meta">{tasks.length === 1 ? "1 task" : `${tasks.length} tasks`}, run at the same time</p>
    <ol>{tasks.map((task, index) => <li key={index}>
      <strong>{label(task, index)}</strong>
      {typeof task.model === "string" && <span className="crew-card-meta"> {task.model}</span>}
      {typeof task.task === "string" && <p>{task.task}</p>}
    </li>)}</ol>
  </div>;
}

/** The pending approval of a bot's tool call, above the message box. */
export function ApprovalCard({ review, position, botName, focusComposer, decide }: {
  review: ToolApproval;
  position: { index: number; count: number };
  botName: string;
  focusComposer(): void;
  decide(decision: ToolDecision): Promise<void>;
}) {
  const [expanded, setExpanded] = useState(false);
  const [deciding, setDeciding] = useState(false);
  const [problem, setProblem] = useState("");
  // Crew features name what their action touches (a computer click names the button) in `target`.
  const target = review.provider === "local" || review.provider.startsWith("crew-") ? requestTarget(review.arguments) : null;
  const detailsId = `approval-details-${review.id}`;
  async function choose(decision: ToolDecision) {
    if (deciding) return;
    setDeciding(true);
    setProblem("");
    focusComposer();
    try { await decide(decision); }
    catch (error) { setProblem((error as Error).message); setDeciding(false); }
  }
  return <section className="crew-card crew-approval" aria-label="Tool approval" aria-describedby={`${detailsId}-scope`}
    onKeyDown={(event) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      event.preventDefault();
      event.stopPropagation();
      void choose("deny");
    }}>
    <div className="crew-card-head">
      <h2>{toolRequestAction(review)}</h2>
      {position.count > 1 && <span className="crew-card-meta">{position.index} of {position.count}</span>}
    </div>
    <p id={`${detailsId}-scope`} className="crew-card-body">{botName} wants to {approvalAction(review)}.</p>
    {target && <pre className="crew-card-command">{review.tool === "bash" && <span aria-hidden>$ </span>}{target}</pre>}
    {review.tool === "subagent" && <SwarmPreview args={review.arguments} />}
    <div className="crew-card-actions">
      <button type="button" className="crew-card-link" aria-expanded={expanded} aria-controls={detailsId} onClick={() => setExpanded(!expanded)}>
        Details <ChevronDown aria-hidden size={13} className={expanded ? "rotate-180" : ""} />
      </button>
      <span className="flex-1" />
      <button type="button" className="button" disabled={deciding} onClick={() => void choose("deny")}>Decline</button>
      <button type="button" className="button" disabled={deciding} onClick={() => void choose("allow-once")}>Allow once</button>
      <button type="button" className="button primary" disabled={deciding} onClick={() => void choose("allow-chat")}>Allow for this chat</button>
      {review.alwaysAllow && <button type="button" className="button" disabled={deciding} onClick={() => void choose("allow-always")}>{review.alwaysAllow === "bot" ? "Always allow for this bot" : "Always allow in this conversation"}</button>}
    </div>
    <div id={detailsId} hidden={!expanded}>
      {expanded && <>
        <p className="crew-card-meta">{review.provider === "local" ? "This computer" : review.providerName ?? review.provider} · {review.account} · <code>{review.tool}</code></p>
        {review.provider === "local" && review.tool === "bash" && <p className="crew-card-meta">Commands run with your user permissions.</p>}
        <pre className="crew-card-args">{JSON.stringify(review.arguments, null, 2)}</pre>
      </>}
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}

/** The message box placeholder while an approval waits. */
export const APPROVAL_BLOCKED_PLACEHOLDER = "Answer the approval above to continue";
