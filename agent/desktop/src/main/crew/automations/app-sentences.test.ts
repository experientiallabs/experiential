import { describe, expect, it } from "vitest";
import { appEventSentence } from "./app-sentences.js";

describe("appEventSentence", () => {
  it("says what a change of each kind of tool means", () => {
    expect(appEventSentence({ connectorName: "GitHub", tool: "github_list_issues", args: { repo: "acme/app" } })).toBe("When a new issue appears in acme/app");
    expect(appEventSentence({ connectorName: "Slack", tool: "slack_read_channel", args: { channel_id: "C1" } })).toBe("When a new message arrives in C1");
    expect(appEventSentence({ connectorName: "GitHub", tool: "github_search_code", args: { query: "TODO" } })).toBe("When new results appear for \"TODO\" in GitHub");
    expect(appEventSentence({ connectorName: "Linear", tool: "frobnicate", args: {} })).toBe("When Linear frobnicate changes");
  });
});
