/**
 * App events in words: "When a new issue appears in GitHub". Pure, shared by the host's tool results
 * and the Automations page.
 */
import type { AppEventSettings } from "./types.js";

const arg = (args: Record<string, unknown>, ...keys: string[]): string | undefined => {
  for (const key of keys) {
    const value = args[key];
    if (typeof value === "string" && value.trim()) return value.trim().slice(0, 60);
  }
  return undefined;
};

/** What a watched tool's change means, by the tool's name; the fallback names the tool in words. */
export function appEventSentence(app: Pick<AppEventSettings, "connectorName" | "tool" | "args">): string {
  const tool = app.tool.replace(/^github_/, "").replace(/^slack_/, "");
  const where = arg(app.args, "repo", "repository", "channel", "channel_id", "project", "base", "table", "list", "owner");
  const query = arg(app.args, "query", "q", "search");
  const place = where ? ` in ${where}` : ` in ${app.connectorName}`;
  if (/pull_request/.test(tool)) return `When a pull request changes${place}`;
  if (/issue/.test(tool)) return `When a new issue appears${place}`;
  if (/commit/.test(tool)) return `When a new commit lands${place}`;
  if (/branch/.test(tool)) return `When a branch changes${place}`;
  if (/read_channel|history|message/.test(tool)) return `When a new message arrives${place}`;
  if (/read_thread|repl/.test(tool)) return `When a thread gets a reply${place}`;
  if (/^search|search_/.test(tool)) return query ? `When new results appear for "${query}"${place}` : `When its search results change${place}`;
  if (/event|calendar/.test(tool)) return `When an event changes${place}`;
  if (/mail|inbox|email/.test(tool)) return `When new mail arrives${place}`;
  if (/record|row|item|task|page|doc/.test(tool)) return `When ${tool.replace(/^(list|get|read|search)_?/, "").replace(/_/g, " ") || "an item"} changes${place}`;
  return `When ${app.connectorName} ${tool.replace(/_/g, " ")} changes`;
}
