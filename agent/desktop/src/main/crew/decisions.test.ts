import { expect, it } from "vitest";
import { DecisionLog, decisionsCsv, MAX_DECISIONS } from "./decisions.js";

it("keeps ids and numbers only, at most 2000, and writes CSV with when,kind,bot,detail", () => {
  const saved: number[] = [];
  const log = new DecisionLog((entries) => saved.push(entries.length));
  log.record({ kind: "route", botId: "b1", channelId: "c1", probability: 0.82 }, 0);
  log.record({ kind: "route", botId: "not an id!" } as never, 1);
  expect(log.list()).toEqual([{ at: 0, kind: "route", botId: "b1", channelId: "c1", probability: 0.82 }, { at: 1, kind: "route" }]);
  for (let index = 0; index < MAX_DECISIONS + 5; index += 1) log.record({ kind: "pause" }, index);
  expect(log.list()).toHaveLength(MAX_DECISIONS);
  const csv = decisionsCsv([{ at: 0, kind: "route", botId: "b1", probability: 0.82 }], () => "Bo, the reviewer", () => "Routed to Bo (0.82)");
  expect(csv).toBe("when,kind,bot,detail\n1970-01-01T00:00:00.000Z,route,\"Bo, the reviewer\",Routed to Bo (0.82)\n");
  const loaded = new DecisionLog();
  loaded.load([{ at: 5, kind: "cap", botId: "b2" }, { kind: "bogus" }]);
  expect(loaded.list()).toEqual([{ at: 5, kind: "cap", botId: "b2" }]);
});
