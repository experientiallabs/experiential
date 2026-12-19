import { useState } from "react";
import { Check, Clock, FilePen, FileText, Globe, Monitor, PanelsTopLeft, Plug, Send, ShieldQuestionMark, SquareTerminal, Users, X, type LucideIcon } from "lucide-react";
import { ApprovalCard as UiApprovalCard, ModelName } from "../../../ui/index.js";
import { toolDisplayName, toolRequestAction } from "../../../../connector-writes.js";
import type { ToolApproval, ToolDecision } from "../../../../shared.js";
import { requestTarget } from "../../../components/Connectors.js";
import { t, useT } from "../../locales/use-locale.js";
import { approvalKind, type ApprovalKind } from "./approval-kind.js";

const MARKS: Readonly<Record<ApprovalKind, LucideIcon>> = {
  shell: SquareTerminal, "file-write": FilePen, "file-read": FileText, web: Globe, browser: PanelsTopLeft, computer: Monitor,
  connector: Plug, send: Send, team: Users, unknown: ShieldQuestionMark,
};

/** The 16px mark of an approval card: what kind of thing the request does. */
export function ApprovalMark({ request }: { request: Pick<ToolApproval, "provider" | "tool" | "sensitive"> }) {
  const Mark = MARKS[approvalKind(request)];
  return <Mark size={16} aria-hidden="true" />;
}

/** Locale keys of what a local tool does, as a phrase that finishes "{name} wants to ...". */
const localVerbs: Readonly<Record<string, string>> = {
  bash: "chatui.approval.verb.bash", write: "chatui.approval.verb.write", edit: "chatui.approval.verb.edit", read: "chatui.approval.verb.read",
  subagent: "chatui.approval.verb.subagent", web_fetch: "chatui.approval.verb.webFetch", web_search: "chatui.approval.verb.webSearch",
  generate_image: "chatui.approval.verb.generateImage", edit_image: "chatui.approval.verb.editImage", generate_video: "chatui.approval.verb.generateVideo",
  speak: "chatui.approval.verb.speak", transcribe: "chatui.approval.verb.transcribe",
};

/** What the bot asks to do, in words that finish "{name} wants to ...". */
export function approvalAction(review: Pick<ToolApproval, "provider" | "providerName" | "tool" | "arguments">): string {
  if (review.provider === "local") { const verb = localVerbs[review.tool]; return verb ? t(verb) : t("chatui.approval.verb.tool", { tool: toolDisplayName(review.tool).toLowerCase() }); }
  const action = toolRequestAction({ ...review, account: "" });
  return t("chatui.approval.verb.remote", { action: `${action.charAt(0).toLowerCase()}${action.slice(1)}`, provider: review.providerName ?? review.provider });
}

/** How an approval ended. */
export type ApprovalOutcome = ToolDecision | "expired" | "cancelled";

/** The status line of a resolved approval. */
export function approvalStatusLine(decision: ApprovalOutcome): string {
  switch (decision) {
    case "allow-once": return t("chatui.approval.status.once");
    case "allow-chat": return t("chatui.approval.status.chat");
    case "allow-always": return t("chatui.approval.status.always");
    case "deny": return t("chatui.approval.status.deny");
    case "expired": return t("chatui.approval.status.expired");
    case "cancelled": return t("chatui.approval.status.cancelled");
  }
}

/** A one-line record of an approval that was answered, for the transcript. */
export function ResolvedApproval({ title, decision }: { title: string; decision: ApprovalOutcome }) {
  useT();
  const allowed = decision === "allow-once" || decision === "allow-chat" || decision === "allow-always";
  return <div className="crew-card-resolved" data-decision={decision}>
    {allowed ? <Check size={13} aria-hidden /> : decision === "deny" ? <X size={13} aria-hidden /> : <Clock size={13} aria-hidden />}
    <span className="text-ink-soft">{title}</span>
    <span className="text-muted">{approvalStatusLine(decision)}</span>
  </div>;
}

interface SwarmTask { agent?: unknown; name?: unknown; task?: unknown; model?: unknown }

/** "2 tasks: writer, Task 2", the one line an approval card shows for a `subagent` call. */
export function swarmLine(args: Record<string, unknown>): string | null {
  const tasks = Array.isArray(args.tasks) ? args.tasks as SwarmTask[] : [];
  if (!tasks.length) return null;
  return `${t("chatui.approval.tasks", { count: tasks.length })}: ${tasks.map(taskLabel).join(", ")}`;
}

function taskLabel(task: SwarmTask, index: number): string {
  return [task.agent, task.name].find((value): value is string => typeof value === "string" && value.trim() !== "") ?? t("chatui.approval.task", { n: index + 1 });
}

/** The tasks of a `subagent` call, shown before the user approves it. */
export function SwarmPreview({ args }: { args: Record<string, unknown> }) {
  const t = useT();
  const tasks = Array.isArray(args.tasks) ? args.tasks as SwarmTask[] : [];
  if (!tasks.length) return null;
  const label = taskLabel;
  return <div className="crew-card-swarm">
    <p className="crew-card-meta">{t("chatui.approval.tasks", { count: tasks.length })}</p>
    <ol>{tasks.map((task, index) => <li key={index}>
      <strong>{label(task, index)}</strong>
      {typeof task.model === "string" && <span className="crew-card-meta"> <ModelName id={task.model} /></span>}
      {typeof task.task === "string" && <p>{task.task}</p>}
    </li>)}</ol>
  </div>;
}

/** The pending approval of a bot's tool call, above the message box: the shared approval card. */
export function ApprovalCard({ review, position, botName, focusComposer, decide }: {
  review: ToolApproval;
  position: { index: number; count: number };
  botName: string;
  focusComposer(): void;
  decide(decision: ToolDecision): Promise<void>;
}) {
  const t = useT();
  const [deciding, setDeciding] = useState(false);
  const [problem, setProblem] = useState("");
  // Crew features name what their action touches (a computer click names the button) in `target`.
  const target = review.tool === "subagent" ? swarmLine(review.arguments)
    : review.provider === "local" || review.provider.startsWith("crew-") ? requestTarget(review.arguments) : null;
  async function choose(decision: ToolDecision) {
    if (deciding) return;
    setDeciding(true);
    setProblem("");
    focusComposer();
    try { await decide(decision); }
    catch (error) { console.warn("approval decision failed", error); setProblem(t("chatui.approval.failed")); setDeciding(false); }
  }
  return <div role="region" aria-label={t("chatui.approval.label")}>
    <UiApprovalCard title={toolRequestAction(review)} summary={t("chatui.approval.wants", { name: botName, action: approvalAction(review) })}
      notes={[...review.sensitive ? [review.sensitive === "outbound" ? t("security.approval.outbound") : t("security.approval.outside")] : [],
        ...review.serverSaysReadOnly && review.sensitive === "outbound" ? [t("security.approval.serverClaim")] : []]}
      onceOnly={!!review.sensitive}
      // A command reads as code; a file, a page or a task list reads as words.
      {...target ? { target, targetIsCode: approvalKind(review) === "shell" } : {}} mark={<ApprovalMark request={review} />} position={position} deciding={deciding} {...problem ? { problem } : {}}
      {...review.alwaysAllow && !review.sensitive ? { alwaysLabel: review.alwaysAllow === "bot" ? t("chatui.approval.alwaysBot") : t("chatui.approval.alwaysChat") } : {}}
      details={<>
        <p>{review.provider === "local" ? t("chatui.approval.thisComputer") : review.providerName ?? review.provider} · {review.account}</p>
        {review.provider === "local" && review.tool === "bash" && <p>{t("chatui.approval.permissions")}</p>}
        {review.tool === "subagent" && <SwarmPreview args={review.arguments} />}
        <pre>{JSON.stringify(review.arguments, null, 2)}</pre>
      </>}
      onDecide={(decision) => void choose(decision)} />
  </div>;
}

/** The message box placeholder while an approval waits (a locale key; the composer translates it). */
export const APPROVAL_BLOCKED_PLACEHOLDER = "chatui.approval.blocked";
