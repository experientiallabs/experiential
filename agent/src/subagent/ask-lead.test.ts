import { describe, expect, it } from "vitest";
import { answeredTask, createAskLeadTool, OPTIONS_PREFIX, QUESTION_PREFIX, questionLines } from "./ask-lead.js";

describe("ask_lead", () => {
  it("ends the subagent's run with the question on one line", async () => {
    const result = await createAskLeadTool().execute("c", { question: "Which\n  tone?", options: [" Formal ", "", "Casual"] }, undefined, undefined, undefined as never);
    expect(result.details).toEqual({ question: "Which tone?", options: ["Formal", "Casual"] });
    expect((result as { terminate?: boolean }).terminate).toBe(true);
    await expect(createAskLeadTool().execute("c", { question: " " }, undefined, undefined, undefined as never)).rejects.toThrow(/Give a question/);
  });

  it("writes marker lines and the answered task", () => {
    expect(questionLines({ question: "Which tone?", options: ["Formal", "Casual"] })).toEqual([`${QUESTION_PREFIX}Which tone?`, `${OPTIONS_PREFIX}["Formal","Casual"]`]);
    expect(questionLines({ question: "Why?", options: [] })).toEqual([`${QUESTION_PREFIX}Why?`]);
    expect(answeredTask("Draft it", " Formal ", "Which tone?")).toBe("Earlier you asked your lead: Which tone?\nYour lead answered: Formal\n\nDraft it");
    expect(answeredTask("Draft it", "Formal", undefined)).toBe("Your lead's answer to your earlier question: Formal\n\nDraft it");
  });
});
