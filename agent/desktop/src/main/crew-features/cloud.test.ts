import { describe, expect, it } from "vitest";
import type { Turn } from "../../shared.js";
import { conversationText, linkOf } from "./cloud.js";

const turn = (id: string, prompt: string, answer: string): Turn => ({ id, index: 0, events: [
  { seq: 1, ts: 1, type: "run_start", runId: id, model: "m", prompt, attachments: [], restored: false },
  { seq: 2, ts: 2, type: "text", delta: answer },
] });

describe("Crew cloud bots", () => {
  it("reads a bot's link only when it names an agent", () => {
    expect(linkOf({ extensions: { cloud: { agentId: "a1" } } })).toEqual({ agentId: "a1" });
    expect(linkOf({ extensions: { cloud: { agentId: "" } } })).toBeNull();
    expect(linkOf({ extensions: {} })).toBeNull();
  });
  it("carries the recent conversation, newest kept within the limit", () => {
    const turns = [turn("1", "old question", "old answer"), turn("2", "new question", "new answer")];
    expect(conversationText(turns, "Nova", "Me")).toBe("Me: old question\n\nNova: old answer\n\nMe: new question\n\nNova: new answer");
    expect(conversationText(turns, "Nova", "Me", 40)).toBe("Me: new question\n\nNova: new answer");
  });
});
