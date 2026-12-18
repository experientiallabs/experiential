import { expect, it } from "vitest";
import type { CrewBot } from "../../../../shared.js";
import { bulkSummary, bulkVerdict } from "./bulk.js";

it("says what each bot gets and sums up", () => {
  const bot = { model: "a" } as CrewBot;
  expect(bulkVerdict(bot, "", false)).toEqual({ kind: "same" });
  expect(bulkVerdict(bot, "a", true)).toEqual({ kind: "same" });
  expect(bulkVerdict(bot, "b", true)).toEqual({ kind: "skip", reason: "busy. Stop its turn, then try again" });
  expect(bulkVerdict(bot, "b", false)).toEqual({ kind: "change" });
  expect(bulkSummary(2, 1, 0)).toBe("2 applied · 1 already set · 0 skipped");
});
