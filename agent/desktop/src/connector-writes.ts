import type { ToolRequest } from "./shared.js";

// The host and the approval panel use the same set of GitHub writes.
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

const toolActions: Readonly<Record<string, string>> = {
  read: "Read file", write: "Write file", edit: "Edit file", bash: "Run a shell command",
  todo_write: "Update task list", ask_user: "Ask a question", web_fetch: "Fetch web page", web_search: "Search the web",
  speak: "Generate speech", transcribe: "Transcribe audio",
  get_file_contents: "Read file", get_commit: "Read commit", issue_read: "Read issue", pull_request_read: "Read pull request",
  slack_send_message: "Send message", slack_read_channel: "Read channel", slack_read_thread: "Read thread",
  computer_screenshot: "See your screen", computer_click: "Click on your screen", computer_move: "Move the pointer", computer_drag: "Drag on your screen",
  computer_scroll: "Scroll on your screen", computer_type: "Type on your screen", computer_key: "Press keys", computer_open_app: "Open an app",
  computer_open_url: "Open a web page", sandbox_exec: "Run a command in the sandbox", request_computer: "Let the bot use a computer",
  browser_open: "Open the bot's browser", browser_navigate: "Go to a page", browser_snapshot: "Read the page", browser_read: "Read the page text",
  browser_screenshot: "See the page", browser_click: "Click in the bot's browser", browser_fill: "Fill a field", browser_type: "Type in the bot's browser",
  browser_press: "Press a key in the bot's browser", browser_select: "Choose an option", browser_check: "Tick a box", browser_hover: "Point at the page",
  browser_drag: "Drag on the page", browser_scroll: "Scroll the page", browser_upload: "Upload a file", browser_eval: "Run a script on the page",
  browser_dialog: "Answer a page dialog", browser_tabs: "List the browser's tabs", browser_close: "Close a tab", browser_restart: "Restart the bot's browser", computer_run_steps: "Run saved steps",
  slack_search_public: "Search public channels", slack_search_public_and_private: "Search Slack conversations", slack_list_user_channels: "List your conversations",
};

export function toolDisplayName(tool: string): string {
  return (tool.charAt(0).toUpperCase() + tool.slice(1)).replaceAll("_", " ");
}

function actionLabel(tool: string) {
  return toolActions[tool] ?? toolDisplayName(tool);
}

export function toolRequestAction({ provider, tool, arguments: args }: ToolRequest): string {
  if (provider !== "github") return actionLabel(tool);
  if (tool === "create_pull_request" && args.draft === true) return "Open draft request";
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
  return githubWriteActions[tool] ?? actionLabel(tool);
}
