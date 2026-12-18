/**
 * App events in words: "When a new issue appears in acme/web". Pure, shared by the host's tool
 * results and the Automations page (A-1048).
 */
import type { AppEventSettings } from "./types.js";

const arg = (args: Record<string, unknown>, ...keys: string[]): string | undefined => {
  for (const key of keys) {
    const value = args[key];
    if (typeof value === "string" && value.trim()) return value.trim().slice(0, 60);
  }
  return undefined;
};

/** What a watched tool's change means, by the tool's name and arguments; the fallback names the tool in words. */
export function appEventSentence(app: Pick<AppEventSettings, "connectorName" | "tool" | "args">): string {
  // Connector tools may carry a server prefix ("github__list_issues") or a vendor one ("slack_read_channel").
  const tool = app.tool.toLowerCase().replace(/^[a-z0-9-]+__/, "").replace(/^(github|slack|gmail|google|notion|linear|jira|airtable)_/, "");
  const where = arg(app.args, "repo", "repository", "channel", "channel_name", "channel_id", "project", "base", "table", "list", "folder", "label", "owner");
  const query = arg(app.args, "query", "q", "search", "text");
  const place = where ? ` in ${where}` : ` in ${app.connectorName}`;
  if (/pull_request|(^|_)prs?($|_)|merge_request/.test(tool)) return `When a pull request changes${place}`;
  if (/issue/.test(tool)) return `When a new issue appears${place}`;
  if (/commit/.test(tool)) return `When a new commit lands${place}`;
  if (/branch/.test(tool)) return `When a branch changes${place}`;
  if (/read_thread|repl/.test(tool)) return `When a thread gets a reply${place}`;
  if (/read_channel|history|message|conversation/.test(tool)) return `When a new message arrives${place}`;
  if (/mail|inbox|email/.test(tool)) {
    const from = arg(app.args, "from", "sender");
    return `When new mail arrives${from ? ` from ${from}` : ""}${place}`;
  }
  if (/event|calendar/.test(tool)) return `When an event changes${place}`;
  if (/^search|_search|query/.test(tool)) return query ? `When new results appear for "${query}"${place}` : `When its search results change${place}`;
  const words = tool.replace(/^(list|get|read|search|fetch)_?/, "").replace(/_/g, " ").trim();
  if (/record|row|item|task|page|doc|file/.test(tool)) return `When ${words ? `a ${words.replace(/s$/, "")}` : "an item"} changes${place}`;
  return `When ${app.connectorName} ${words || tool.replace(/_/g, " ")} ${/s$/.test(words) ? "change" : "changes"}`;
}
