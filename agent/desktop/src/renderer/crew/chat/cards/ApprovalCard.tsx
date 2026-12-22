import { useContext, useState } from "react";
import { Check, Clock, FilePen, FileText, Globe, Monitor, PanelsTopLeft, Plug, Send, ShieldQuestionMark, SquareTerminal, Users, X, type LucideIcon } from "lucide-react";
import { ApprovalCard as UiApprovalCard, ModelName } from "../../../ui/index.js";
import { crewAgentName, type ApprovalOutcome, type ApprovalRecord, type CrewBot, type ToolApproval, type ToolDecision } from "../../../../shared.js";
import { CrewViewContext } from "../../view.js";
import { requestTarget } from "../../../components/Connectors.js";
import { t, useT } from "../../locales/use-locale.js";
import { approvalKind, type ApprovalKind } from "./approval-kind.js";
import { approvalPhrase, capitalized, toolPhrase } from "../../tool-phrase.js";

const MARKS: Readonly<Record<ApprovalKind, LucideIcon>> = {
  shell: SquareTerminal, "file-write": FilePen, "file-read": FileText, web: Globe, browser: PanelsTopLeft, computer: Monitor,
  connector: Plug, send: Send, team: Users, unknown: ShieldQuestionMark,
};

/** The 16px mark of an approval card: what kind of thing the request does. */
export function ApprovalMark({ request }: { request: Pick<ToolApproval, "provider" | "tool" | "sensitive"> }) {
  const Mark = MARKS[approvalKind(request)];
  return <Mark size={16} aria-hidden="true" />;
}

/** What the bot asks to do, in words that finish "{name} wants to ...": a connector's action names its app. */
export function approvalAction(review: Pick<ToolApproval, "provider" | "providerName" | "tool" | "arguments">): string {
  return approvalPhrase(t, review);
}

/** The card's title: the action alone, "Send a message". */
export function approvalTitle(review: Pick<ToolApproval, "provider" | "providerName" | "tool" | "arguments">): string {
  return capitalized(toolPhrase(t, review.tool, review.arguments, "ask"));
}

export type { ApprovalOutcome };

/** Whether a connector call fetches a file to this computer ("download_file", "get_attachment"). */
export function fetchesFile(review: Pick<ToolApproval, "provider" | "tool">): boolean {
  if (review.provider === "local") return false;
  const words = review.tool.toLowerCase().split(/[^a-z0-9]+/);
  return words.includes("download") || (words.some((word) => ["get", "fetch", "export"].includes(word)) && words.some((word) => ["file", "files", "attachment", "attachments", "document"].includes(word)));
}

/** A pending card's title: a question for what leaves or arrives on the person's behalf, else the action. */
export function pendingTitle(review: Pick<ToolApproval, "provider" | "providerName" | "tool" | "arguments" | "sensitive">): string {
  if (review.sensitive === "outbound") return t("approvals.title.send");
  if (fetchesFile(review)) return t("approvals.title.getFile");
  return approvalTitle(review);
}

/** The status line of a resolved approval. */
export function approvalStatusLine(decision: ApprovalOutcome): string {
  switch (decision) {
    case "allow-once": return t("chatui.approval.status.once");
    case "allow-turn": return t("approvals.status.turn");
    case "allow-chat": return t("chatui.approval.status.chat");
    case "allow-always": return t("chatui.approval.status.always");
    case "deny": return t("chatui.approval.status.deny");
    case "expired": return t("chatui.approval.status.expired");
    case "cancelled": return t("chatui.approval.status.cancelled");
  }
}

/** A one-line record of an approval that was answered, for the transcript. */
export function ResolvedApproval({ title, decision, byVoice = false }: { title: string; decision: ApprovalOutcome; byVoice?: boolean }) {
  useT();
  const allowed = decision === "allow-once" || decision === "allow-turn" || decision === "allow-chat" || decision === "allow-always";
  return <div className="crew-card-resolved" data-decision={decision}>
    {allowed ? <Check size={13} aria-hidden /> : decision === "deny" ? <X size={13} aria-hidden /> : <Clock size={13} aria-hidden />}
    <span className="text-ink-soft">{title}</span>
    <span className="text-muted">{approvalStatusLine(decision)}{byVoice ? ` · ${t("voice.call.byVoice")}` : ""}</span>
  </div>;
}

/** A bot deletion's card words: "Delete Orin?" and "Nova asks because: ...". */
export function deletionWords(args: Record<string, unknown>, asking: string, bots: readonly CrewBot[]): { title: string; summary: string } {
  const named = typeof args.bot === "string" ? args.bot.trim().replace(/^@/, "") : "";
  // The bot as the roster names it (the tool takes an id or an @name), else as the asking bot wrote it.
  const name = bots.find((bot) => bot.id === named || crewAgentName(bot) === crewAgentName({ name: named }))?.name ?? named;
  const reason = typeof args.reason === "string" && args.reason.trim() ? args.reason.trim() : "";
  return { title: t("roster.delete.title", { name }),
    summary: reason ? t("roster.delete.because", { bot: asking, reason }) : t("roster.delete.asks", { bot: asking }) };
}

/** The settled lines of a turn's answered approvals, where their cards were. */
export function SettledApprovals({ records }: { records: readonly ApprovalRecord[] | undefined }) {
  useT();
  if (!records?.length) return null;
  return <div className="crew-msg-column" role="list" aria-label={t("approvals.settled")}>
    {records.map((record) => <div role="listitem" key={record.id}><ResolvedApproval title={approvalTitle(record)} decision={record.outcome} byVoice={record.byVoice === true} /></div>)}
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
export function ApprovalCard({ review, position, botName, focusComposer, decide, cancelTurn, perRequest = false }: {
  review: ToolApproval;
  position: { index: number; count: number };
  botName: string;
  focusComposer(): void;
  decide(decision: ToolDecision): Promise<void>;
  /** Stops the turn that asked: the card settles as Cancelled. */
  cancelTurn?(): void;
  /** Offers "Allow for this request" (Crew); the classic window keeps its three choices. */
  perRequest?: boolean;
}) {
  const t = useT();
  const view = useContext(CrewViewContext);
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
  // Deleting a bot asks in its own words: which bot, and why the asking bot wants it gone.
  const deletion = review.sensitive === "destructive" && review.tool === "propose_bot_deletion" ? deletionWords(review.arguments, botName, view?.roster.bots ?? []) : null;
  return <div role="region" aria-label={t("chatui.approval.label")}>
    <UiApprovalCard title={deletion?.title ?? pendingTitle(review)} summary={deletion?.summary ?? t("chatui.approval.wants", { name: botName, action: approvalAction(review) })}
      {...deletion ? { answers: { decline: t("roster.delete.keep"), allow: t("roster.delete.confirm") } } : {}}
      // An outbound action needs no note: its verb and "Allow once" already say it is asked each time.
      notes={[...review.sensitive === "outside-workspace" ? [t("security.approval.outside")] : [],
        ...review.sensitive === "destructive" && !deletion ? [t("approvals.destructive")] : [],
        ...review.sensitive === "app-settings" ? [t("roster.approval.appSettings")] : [],
        ...review.autoReview ? [t("approvals.autoAsked", { reason: review.autoReview })] : [],
        ...review.serverSaysReadOnly && review.sensitive === "outbound" ? [t("security.approval.serverClaim")] : []]}
      onceOnly={!!review.sensitive}
      // One request: never for a call that sends something out (its words already say it is asked each time).
      {...perRequest && !review.sensitive && approvalKind(review) !== "send" ? { turnLabel: t("approvals.turn") } : {}}
      {...cancelTurn ? { cancelLabel: t("approvals.cancelTurn"), onCancel: cancelTurn } : {}}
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
