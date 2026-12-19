import { describe, expect, it } from "vitest";
import { t } from "./locales/use-locale.js";
import { capitalized, knownTool, toolPhrase } from "./tool-phrase.js";

describe("tool phrases", () => {
  it("names every kind of tool in plain words, never by its id", () => {
    expect(toolPhrase(t, "ask_user", {}, "past")).toBe("Asked you a question");
    expect(toolPhrase(t, "todo_write", {}, "now")).toBe("Updating the plan");
    expect(toolPhrase(t, "computer_screenshot", {}, "ask")).toBe("look at your screen");
    expect(toolPhrase(t, "computer_click", { x: 1 }, "past")).toBe("Clicked on your screen");
    expect(toolPhrase(t, "computer_open_app", {}, "past")).toBe("Used your computer");
    expect(toolPhrase(t, "board_add_card", {}, "past")).toBe("Updated the board");
    expect(toolPhrase(t, "talk_to_bot", {}, "now")).toBe("Talking with the team");
    expect(toolPhrase(t, "request_credential", {}, "past")).toBe("Asked you for help");
    for (const id of ["ask_user", "todo_write", "computer_click", "send_message", "talk_to_bot", "board_add_card", "make_widgets"]) {
      for (const tense of ["now", "past", "ask"] as const) expect(toolPhrase(t, id, {}, tense)).not.toMatch(/_/);
    }
  });
  it("reads a connector's tool by its verb, and names the app when the tool is unknown", () => {
    expect(toolPhrase(t, "send_message", {}, "ask", { app: "Team Chat", inApp: true })).toBe("send a message in Team Chat");
    expect(toolPhrase(t, "slack_send_message__2", {}, "past")).toBe("Sent a message");
    expect(toolPhrase(t, "search_messages", {}, "now")).toBe("Looking something up");
    expect(toolPhrase(t, "frobnicate", {}, "now", { app: "Team Chat" })).toBe("Using Team Chat");
    expect(toolPhrase(t, "frobnicate", {}, "past")).toBe("Used a tool");
    expect(knownTool("frobnicate")).toBe(false);
  });
  it("capitalizes a phrase for a title", () => {
    expect(capitalized("look at your screen")).toBe("Look at your screen");
  });
});
