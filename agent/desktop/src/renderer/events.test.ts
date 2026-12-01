import { expect, it } from "vitest";
import { mergeTurns, turnView } from "./events.js";

it("merges history with a live stream without losing or duplicating text", () => {
  const first = { seq: 1, ts: 1, type: "text" as const, delta: "Hello " };
  const second = { seq: 2, ts: 2, type: "text" as const, delta: "world" };
  const result = mergeTurns([{ id: "a", events: [second] }], [{ id: "a", events: [first, second] }]);
  expect(turnView(result[0]!.events).text).toBe("Hello world");
});
