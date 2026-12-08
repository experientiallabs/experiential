import type { ToolRequest } from "./shared.js";

// The host and approval dialog use the same set of GitHub writes.
export const githubWriteActions: Readonly<Record<string, string>> = {
  issue_write: "Save issue",
  add_issue_comment: "Post comment",
  create_branch: "Create branch",
  push_files: "Commit files",
  create_or_update_file: "Commit file",
  delete_file: "Delete file",
  create_pull_request: "Open pull request",
  update_pull_request: "Update pull request",
  update_pull_request_branch: "Update pull request branch",
  pull_request_review_write: "Update review",
  add_comment_to_pending_review: "Add review comment",
  add_reply_to_pull_request_comment: "Reply to review comment",
  merge_pull_request: "Merge pull request",
};

function githubAction(tool: string, args: Record<string, unknown>): string {
  if (tool === "create_pull_request" && args.draft === true) return "Open draft pull request";
  if (tool === "update_pull_request" && args.state === "closed") return "Close pull request";
  if (tool === "issue_write" && args.method === "create") return "Create issue";
  if (tool === "pull_request_review_write") {
    if (args.method === "delete_pending") return "Delete pending review";
    if (args.method === "resolve_thread") return "Resolve review thread";
    if (args.method === "unresolve_thread") return "Reopen review thread";
    if (args.event === "APPROVE") return "Approve pull request";
    if (args.event === "REQUEST_CHANGES") return "Request changes";
    if (args.method === "submit_pending" || args.event === "COMMENT") return "Submit review";
    if (args.method === "create") return "Create review";
  }
  return githubWriteActions[tool] ?? tool.replaceAll("_", " ");
}

export function describeToolRequest({ provider, account, tool, arguments: args }: ToolRequest) {
  if (provider === "local") return { action: tool, destination: account, summary: args.command ?? args.path ?? args.url };
  if (provider === "slack") {
    const where = [args.channel_id ?? args.channel ?? "Slack", args.thread_ts && `thread ${args.thread_ts}`];
    const action = tool === "slack_send_message" ? "Send message" : tool.replace(/^slack_/, "").replaceAll("_", " ");
    return { action, destination: where.filter(Boolean).join(" · "), summary: args.content ?? args.message ?? args.text ?? args.query };
  }

  const number = args.pullNumber ?? args.issue_number;
  const repo = [args.owner, args.repo].filter(Boolean).join("/") || "GitHub";
  const destination = [number == null ? repo : `${repo} #${number}`];
  if (tool === "pull_request_review_write" && (args.method === "resolve_thread" || args.method === "unresolve_thread")) {
    return { action: githubAction(tool, args), destination: `Review thread ${args.threadId}`, summary: "" };
  }
  if (args.commentId) destination.push(`comment ${args.commentId}`);
  if (args.head && args.base) destination.push(`${args.head} → ${args.base}`);
  else if (args.base) destination.push(`base ${args.base}`);
  if (args.branch) destination.push(args.from_branch ? `${args.from_branch} → ${args.branch}` : String(args.branch));
  if (args.path) destination.push(args.line ? `${args.path}:${args.line}` : String(args.path));

  const summary = [args.title, args.body, args.message, args.commit_title, args.commit_message];
  if (Array.isArray(args.files)) {
    summary.push(args.files.map(file => file?.path).filter(Boolean).join("\n"));
  }
  return { action: githubAction(tool, args), destination: destination.join(" · "), summary: summary.filter(Boolean).join("\n\n") };
}
