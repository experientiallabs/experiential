import { describe, expect, it } from "vitest";
import { askedQuestions, askThroughUi, composeAnswers, createAskUserTool, MAX_QUESTIONS, TYPE_OWN_ANSWER } from "./ask-user.js";

function ui(select: string | undefined, input: string | undefined) {
  const calls: string[] = [];
  return {
    calls,
    select: async (title: string, options: string[]) => {
      calls.push(`select:${title}:${options.join("|")}`);
      return select;
    },
    input: async (title: string) => {
      calls.push(`input:${title}`);
      return input;
    }
  };
}

describe("ask_user", () => {
  it("offers the options plus free text, and falls through to input when chosen", async () => {
    const pick = ui("Q2", undefined);
    expect(await askThroughUi(pick, "Which?", ["Q1", "Q2"])).toBe("Q2");
    expect(pick.calls).toEqual([`select:Which?:Q1|Q2|${TYPE_OWN_ANSWER}`]);
    const typed = ui(TYPE_OWN_ANSWER, "Q3");
    expect(await askThroughUi(typed, "Which?", ["Q1"])).toBe("Q3");
    expect(await askThroughUi(ui(undefined, "free"), "Open?", [])).toBe("free");
  });

  it("returns the answer to the model when there is a UI", async () => {
    const result = await createAskUserTool().execute("c", { question: "Which?", options: ["A", "B"] }, undefined, undefined, { hasUI: true, ui: ui("B", undefined) } as never);
    expect(result.content[0]).toEqual({ type: "text", text: "The user answered: B" });
    expect(result.details).toEqual({ question: "Which?", options: ["A", "B"], answer: "B" });
    expect((result as { terminate?: boolean }).terminate).toBeUndefined();
  });

  it("ends the turn with the question in details when there is no UI", async () => {
    const result = await createAskUserTool().execute("c", { question: "Which?" }, undefined, undefined, { hasUI: false } as never);
    expect(result.details).toEqual({ question: "Which?", options: [] });
    expect((result as { terminate?: boolean }).terminate).toBe(true);
  });

  it("asks several questions at once and keeps question and options as the first one", async () => {
    const questions = [{ question: "Which plan?", options: ["Basic", " Pro ", ""] }, { question: "Which regions?", options: ["EU", "US"], multiple: true }];
    const result = await createAskUserTool().execute("c", { questions }, undefined, undefined, { hasUI: false } as never);
    expect(result.details).toEqual({
      question: "Which plan?",
      options: ["Basic", "Pro"],
      questions: [{ question: "Which plan?", options: ["Basic", "Pro"] }, { question: "Which regions?", options: ["EU", "US"], multiple: true }]
    });
    expect((result as { terminate?: boolean }).terminate).toBe(true);
    expect(result.content[0]).toEqual({ type: "text", text: "Questions shown to the user. Wait for their answer in the next message." });
  });

  it("asks each question through the UI and returns one composed answer", async () => {
    const answers = ["Pro", "EU, US"];
    const surface = { select: async () => answers[0], input: async () => answers[1] };
    const result = await createAskUserTool().execute(
      "c",
      { questions: [{ question: "Which plan?", options: ["Basic", "Pro"] }, { question: "Which regions?", options: ["EU", "US"], multiple: true }] },
      undefined,
      undefined,
      { hasUI: true, ui: surface } as never
    );
    expect(result.content[0]).toEqual({ type: "text", text: "The user answered: 1. Which plan?\nPro\n\n2. Which regions?\nEU, US" });
  });

  it("refuses a call with no question and too many questions", async () => {
    expect(askedQuestions({})).toBe("Give a question (or questions) to ask.");
    expect(askedQuestions({ questions: Array.from({ length: MAX_QUESTIONS + 1 }, (_, i) => ({ question: `Q${i}` })) })).toContain("at most");
    await expect(createAskUserTool().execute("c", { question: " " }, undefined, undefined, { hasUI: false } as never)).rejects.toThrow("Give a question");
    expect(composeAnswers([{ question: "Only?", options: [] }], ["yes"])).toBe("yes");
    expect(composeAnswers([{ question: "A?", options: [] }, { question: "B?", options: [] }], ["x", ""])).toBe("1. A?\nx\n\n2. B?\n(no answer)");
  });
});
