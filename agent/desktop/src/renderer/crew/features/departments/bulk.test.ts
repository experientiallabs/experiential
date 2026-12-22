import { expect, it } from "vitest";
import type { CrewBot } from "../../../../shared.js";
import { bulkSummary, bulkVerdict, type BulkChange } from "./bulk.js";

it("says what each bot gets and sums up", () => {
  const bot = { model: "a", settings: { reasoningEffort: null, approval: { level: "ask", allowlist: [] } } } as unknown as CrewBot;
  const change = (patch: Partial<BulkChange>): BulkChange => ({ model: "", effort: "", approval: "", ...patch });
  expect(bulkVerdict(bot, change({}), false)).toEqual({ kind: "same" });
  expect(bulkVerdict(bot, change({ model: "a" }), true)).toEqual({ kind: "same" });
  expect(bulkVerdict(bot, change({ model: "b" }), true)).toEqual({ kind: "skip", reason: "busy. Stop its turn, then try again" });
  expect(bulkVerdict(bot, change({ model: "b" }), false)).toEqual({ kind: "change" });
  // Effort and approval count as changes too; Auto is the same as no effort.
  expect(bulkVerdict(bot, change({ effort: "auto" }), false)).toEqual({ kind: "same" });
  expect(bulkVerdict(bot, change({ effort: "high" }), false)).toEqual({ kind: "change" });
  expect(bulkVerdict(bot, change({ approval: "full" }), false)).toEqual({ kind: "change" });
  expect(bulkSummary(2, 1, 0)).toBe("2 applied · 1 already set · 0 skipped");
});
