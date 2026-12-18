/**
 * The unattended-run guard of a cron session: nobody is there to approve a tool call, so every
 * tool that would need approval is declined unless the cron was created with it in its allow list
 * (`--allow bash,edit` or `--allow '*'`).
 *
 * A tool needs approval unless it only reads: the file readers and searches, web search and page
 * reading, the task list, and any tool whose annotations say it is read-only and not destructive
 * (the hints MCP servers and extensions declare). `ask_user` is always declined unless allowed:
 * there is nobody to answer it, so the model is told to decide itself.
 */

import type { ExtensionFactory } from "@earendil-works/pi-coding-agent";

/** Tools a cron may always use: they read, they do not change anything. */
export const CRON_READ_ONLY_TOOLS: readonly string[] = ["read", "grep", "find", "ls", "web_search", "web_fetch", "todo_write"];

/** What a cron's system prompt says about running unattended. */
export const CRON_PROMPT = [
  "## Scheduled run",
  "",
  "This is a scheduled run of a cron: nobody is watching and nobody can answer questions.",
  "Do the task on your own, choosing sensible defaults instead of asking.",
  "A tool call that needs approval may be declined; when one is, continue with what you can do and say in your final message what was not done and why.",
  "End with a short, self-contained report of what you did and found."
].join("\n");

/** Hints a tool declares (MCP tool annotations). */
export interface ToolHints {
  readOnlyHint?: boolean;
  destructiveHint?: boolean;
}

/** Whether a cron may call a tool without asking. */
export function cronPermitsTool(name: string, allow: readonly string[], hints?: ToolHints): boolean {
  if (allow.includes("*") || allow.includes(name)) return true;
  if (name === "ask_user") return false;
  if (CRON_READ_ONLY_TOOLS.includes(name)) return true;
  return hints?.readOnlyHint === true && hints.destructiveHint !== true;
}

/** Why a declined call was declined, for the model. */
export function declinedReason(name: string): string {
  if (name === "ask_user") return "ask_user was declined: this is an unattended scheduled run and nobody can answer. Decide with a sensible default and say which in your report.";
  return `${name} was declined: it needs approval and this scheduled run is unattended. Recreate the cron with --allow ${name} to let it run ${name}.`;
}

/** The guard extension for one cron's allow list. */
export function createCronGuardExtension(allow: readonly string[]): ExtensionFactory {
  return (pi) => {
    pi.on("tool_call", (event) => {
      const hints = pi.getAllTools().find((tool) => tool.name === event.toolName)?.annotations as ToolHints | undefined;
      if (cronPermitsTool(event.toolName, allow, hints)) return undefined;
      return { block: true, reason: declinedReason(event.toolName) };
    });
  };
}
