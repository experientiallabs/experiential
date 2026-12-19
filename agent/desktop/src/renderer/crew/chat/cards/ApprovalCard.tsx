import { useState } from "react";
import { Check, ChevronDown, Clock, X } from "lucide-react";
import { toolDisplayName, toolRequestAction } from "../../../../connector-writes.js";
import type { ToolApproval, ToolDecision } from "../../../../shared.js";
import { requestTarget } from "../../../components/Connectors.js";
import { t, useT } from "../../locales/use-locale.js";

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

/** The tasks of a `subagent` call, shown before the user approves it. */
export function SwarmPreview({ args }: { args: Record<string, unknown> }) {
  const t = useT();
  const tasks = Array.isArray(args.tasks) ? args.tasks as SwarmTask[] : [];
  if (!tasks.length) return null;
  const label = (task: SwarmTask, index: number) => [task.agent, task.name].find((value): value is string => typeof value === "string" && value.trim() !== "") ?? t("chatui.approval.task", { n: index + 1 });
  return <div className="crew-card-swarm">
    <p className="crew-card-meta">{t("chatui.approval.tasks", { count: tasks.length })}</p>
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
  const t = useT();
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
  return <section className="crew-card crew-approval" aria-label={t("chatui.approval.label")} aria-describedby={`${detailsId}-scope`}
    onKeyDown={(event) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      event.preventDefault();
      event.stopPropagation();
      void choose("deny");
    }}>
    <div className="crew-card-head">
      <h2>{toolRequestAction(review)}</h2>
      {position.count > 1 && <span className="crew-card-meta">{t("chatui.find.count", { current: position.index, total: position.count })}</span>}
    </div>
    <p id={`${detailsId}-scope`} className="crew-card-body">{t("chatui.approval.wants", { name: botName, action: approvalAction(review) })}</p>
    {review.sensitive && <p className="crew-card-meta" data-sensitive={review.sensitive}>{review.sensitive === "outbound" ? t("security.approval.outbound") : t("security.approval.outside")}</p>}
    {review.serverSaysReadOnly && review.sensitive === "outbound" && <p className="crew-card-meta">{t("security.approval.serverClaim")}</p>}
    {target && <pre className="crew-card-command">{review.tool === "bash" && <span aria-hidden>$ </span>}{target}</pre>}
    {review.tool === "subagent" && <SwarmPreview args={review.arguments} />}
    <div className="crew-card-actions">
      <button type="button" className="crew-card-link" aria-expanded={expanded} aria-controls={detailsId} onClick={() => setExpanded(!expanded)}>
        {t("chatui.handoff.details")} <ChevronDown aria-hidden size={13} className={expanded ? "rotate-180" : ""} />
      </button>
      <span className="flex-1" />
      <button type="button" className="button" disabled={deciding} onClick={() => void choose("deny")}>{t("chatui.approval.decline")}</button>
      <button type="button" className={review.sensitive ? "button primary" : "button"} disabled={deciding} onClick={() => void choose("allow-once")}>{t("chatui.approval.once")}</button>
      {!review.sensitive && <button type="button" className="button primary" disabled={deciding} onClick={() => void choose("allow-chat")}>{t("chatui.approval.chat")}</button>}
      {review.alwaysAllow && !review.sensitive && <button type="button" className="button" disabled={deciding} onClick={() => void choose("allow-always")}>{review.alwaysAllow === "bot" ? t("chatui.approval.alwaysBot") : t("chatui.approval.alwaysChat")}</button>}
    </div>
    <div id={detailsId} hidden={!expanded}>
      {expanded && <>
        <p className="crew-card-meta">{review.provider === "local" ? t("chatui.approval.thisComputer") : review.providerName ?? review.provider} · {review.account} · <code>{review.tool}</code></p>
        {review.provider === "local" && review.tool === "bash" && <p className="crew-card-meta">{t("chatui.approval.permissions")}</p>}
        <pre className="crew-card-args">{JSON.stringify(review.arguments, null, 2)}</pre>
      </>}
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}

/** The message box placeholder while an approval waits (a locale key; the composer translates it). */
export const APPROVAL_BLOCKED_PLACEHOLDER = "chatui.approval.blocked";
