import type { ToolRequest } from "../../../../shared.js";

/** What an approval asks for, as far as its mark and target styling care. */
export type ApprovalKind = "shell" | "file-write" | "file-read" | "web" | "browser" | "computer" | "connector" | "send" | "team" | "unknown";

const LOCAL: Readonly<Record<string, ApprovalKind>> = {
  bash: "shell", write: "file-write", edit: "file-write", multi_edit: "file-write", apply_patch: "file-write", notebook_edit: "file-write",
  read: "file-read", ls: "file-read", glob: "file-read", grep: "file-read",
  web_fetch: "web", web_search: "web", host_browser: "browser", subagent: "team",
};

/** A word of a snake_case tool name (`slack_send_message` has `send`). */
const hasWord = (tool: string, words: readonly string[]) => tool.toLowerCase().split(/[^a-z0-9]+/).some((word) => words.includes(word));

/**
 * The kind of a tool request, from where it comes and what it is called: a local tool by its name, the
 * computer and the bot browser by their feature, a request that leaves the computer as a send, any
 * other connector as a connector call. Unknown when nothing says more.
 */
export function approvalKind(review: Pick<ToolRequest, "provider" | "tool" | "sensitive">): ApprovalKind {
  const { provider, tool } = review;
  if (provider === "local") return LOCAL[tool] ?? "unknown";
  if (provider === "crew-computer" || tool.startsWith("computer_")) return "computer";
  if (provider === "crew-bot-browser" || tool.startsWith("browser_")) return "browser";
  if (review.sensitive === "destructive") return "team";
  if (hasWord(tool, ["run", "exec", "shell", "command"])) return "shell";
  if (review.sensitive === "outbound" || hasWord(tool, ["send", "post", "reply", "publish", "email"])) return "send";
  if (hasWord(tool, ["teammate", "teammates", "delegate", "handoff"])) return "team";
  return provider.startsWith("crew-") ? "unknown" : "connector";
}
