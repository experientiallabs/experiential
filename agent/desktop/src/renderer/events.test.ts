import { expect, it } from "vitest";
import { mergeTurns, turnView } from "./events.js";

it("merges history with a live stream without losing or duplicating text", () => {
  const first = { seq: 1, ts: 1, type: "text" as const, delta: "Hello " };
  const second = { seq: 2, ts: 2, type: "text" as const, delta: "world" };
  const result = mergeTurns([{ id: "a", index: 0, events: [second] }], [{ id: "a", index: 0, events: [first, second] }]);
  expect(turnView(result[0]!.events).text).toBe("Hello world");
});
it("keeps unreadable turns in saved order when history arrives after live events", () => {
  const text = { seq: 1, ts: 1, type: "text" as const, delta: "latest" };
  const result = mergeTurns([{ id: "last", index: 2, events: [text] }], [
    { id: "first", index: 0, events: [{ ...text, ts: 100, delta: "earlier" }] },
    { id: "missing", index: 1, events: [], loadError: "Too large to display" },
    { id: "last", index: 2, events: [text] },
  ]);
  expect(result.map((turn) => turn.id)).toEqual(["first", "missing", "last"]);
  expect(result[1]?.loadError).toBe("Too large to display");
  expect(mergeTurns(result, [{ id: "missing", index: 1, events: [text], loadError: undefined }])[1]?.loadError).toBeUndefined();
});
