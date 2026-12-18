import { expect, it } from "vitest";
import { appEventSentence } from "./app-sentences.js";

const sentence = (tool: string, args: Record<string, unknown> = {}, connectorName = "GitHub") => appEventSentence({ connectorName, tool, args });

it("words app events from the polled tool and its arguments", () => {
  expect(sentence("list_issues", { repo: "acme/web" })).toBe("When a new issue appears in acme/web");
  expect(sentence("github__list_pull_requests")).toBe("When a pull request changes in GitHub");
  expect(sentence("list_commits")).toBe("When a new commit lands in GitHub");
  expect(sentence("slack_read_channel", { channel: "#sales" }, "Slack")).toBe("When a new message arrives in #sales");
  expect(sentence("read_thread", {}, "Slack")).toBe("When a thread gets a reply in Slack");
  expect(sentence("search_code", { query: "TODO" })).toBe('When new results appear for "TODO" in GitHub');
  expect(sentence("search_messages", {}, "Slack")).toBe("When a new message arrives in Slack");
  expect(sentence("list_emails", { from: "globex.com" }, "Gmail")).toBe("When new mail arrives from globex.com in Gmail");
  expect(sentence("list_records", { table: "Leads" }, "Airtable")).toBe("When a record changes in Leads");
  expect(sentence("list_workflow_runs")).toBe("When GitHub workflow runs change");
});
