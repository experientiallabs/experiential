import { useState } from "react";
import { FilePen, FileText, Globe, PanelsTopLeft, Plug, Send, ShieldQuestionMark, SquareTerminal, Users, type LucideIcon } from "lucide-react";
import { ApprovalCard as UiApprovalCard, ModelName } from "../ui/index.js";
import type { ToolApproval, ToolDecision } from "../../shared.js";
import { requestTarget } from "../components/Connectors.js";
import { t } from "../locale/use-locale.js";
import { approvalKind, type ApprovalKind } from "./approval-kind.js";
import { approvalPhrase, capitalized, toolPhrase } from "./tool-phrase.js";

const MARKS: Readonly<Record<ApprovalKind, LucideIcon>> = {
  shell: SquareTerminal, "file-write": FilePen, "file-read": FileText, web: Globe, browser: PanelsTopLeft,
  connector: Plug, send: Send, team: Users, unknown: ShieldQuestionMark,
};

/** The 16px mark of an approval card: what kind of thing the request does. */
export function ApprovalMark({ request }: { request: Pick<ToolApproval, "provider" | "tool" | "sensitive"> }) {
  const Mark = MARKS[approvalKind(request)];
  return <Mark size={16} aria-hidden="true" />;
}

/** What Exp Desktop asks to do, in words that finish "Exp Desktop wants to ...": a connector's action names its app. */
export function approvalAction(review: Pick<ToolApproval, "provider" | "providerName" | "tool" | "arguments">): string {
  return approvalPhrase(t, review);
}

/** The card's title: the action alone, "Send a message". */
export function approvalTitle(review: Pick<ToolApproval, "provider" | "providerName" | "tool" | "arguments">): string {
  return capitalized(toolPhrase(t, review.tool, review.arguments, "ask"));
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
  const tasks = Array.isArray(args.tasks) ? args.tasks as SwarmTask[] : [];
  if (!tasks.length) return null;
  const label = taskLabel;
  return <div className="approval-swarm">
    <p className="approval-meta">{t("chatui.approval.tasks", { count: tasks.length })}</p>
    <ol>{tasks.map((task, index) => <li key={index}>
      <strong>{label(task, index)}</strong>
      {typeof task.model === "string" && <span className="approval-meta"> <ModelName id={task.model} /></span>}
      {typeof task.task === "string" && <p>{task.task}</p>}
    </li>)}</ol>
  </div>;
}

/** The pending approval of a tool call, in the conversation under the turn that asked: the shared approval card. */
export function ApprovalCard({ review, position, agentName, focusComposer, decide }: {
  review: ToolApproval;
  position: { index: number; count: number };
  agentName: string;
  focusComposer(): void;
  decide(decision: ToolDecision): Promise<void>;
}) {
  const [deciding, setDeciding] = useState(false);
  const [problem, setProblem] = useState("");
  // A local tool names what it touches (the command, the file, the page) in `target`.
  const target = review.tool === "subagent" ? swarmLine(review.arguments)
    : review.provider === "local" ? requestTarget(review.arguments) : null;
  async function choose(decision: ToolDecision) {
    if (deciding) return;
    setDeciding(true);
    setProblem("");
    focusComposer();
    try { await decide(decision); }
    catch (error) { console.warn("approval decision failed", error); setProblem(t("chatui.approval.failed")); setDeciding(false); }
  }
  return <div role="region" aria-label={t("chatui.approval.label")}>
    <UiApprovalCard title={approvalTitle(review)} summary={t("chatui.approval.wants", { name: agentName, action: approvalAction(review) })}
      // An outbound action needs no note: its verb and "Allow once" already say it is asked each time.
      notes={[...review.sensitive === "outside-workspace" ? [t("security.approval.outside")] : [],
        ...review.serverSaysReadOnly && review.sensitive === "outbound" ? [t("security.approval.serverClaim")] : []]}
      onceOnly={!!review.sensitive}
      // A command reads as code; a file, a page or a task list reads as words.
      {...target ? { target, targetIsCode: approvalKind(review) === "shell" } : {}} mark={<ApprovalMark request={review} />} position={position} deciding={deciding} {...problem ? { problem } : {}}
      {...review.alwaysAllow && !review.sensitive ? { alwaysLabel: t("chatui.approval.alwaysChat") } : {}}
      details={<>
        <p>{review.provider === "local" ? t("chatui.approval.thisComputer") : review.providerName ?? review.provider} · {review.account}</p>
        {review.provider === "local" && review.tool === "bash" && <p>{t("chatui.approval.permissions")}</p>}
        {review.tool === "subagent" && <SwarmPreview args={review.arguments} />}
        <pre>{JSON.stringify(review.arguments, null, 2)}</pre>
      </>}
      onDecide={(decision) => void choose(decision)} />
  </div>;
}
