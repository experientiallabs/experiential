import { expect, it } from "vitest";
import { MAX_POINTS, PendingPoints } from "./points.js";

it("holds up to four pictures per chat, names them in one note, and lets the next run take them", () => {
  const points = new PendingPoints();
  points.add("c1", { kind: "area", frameId: "f-aaaaaa-11111111", line: "the area from 1,2 to 3,4 of picture f-aaaaaa-11111111" });
  const [first, second] = points.add("c1", { kind: "spot", frameId: "f-bbbbbb-22222222", line: "the spot at 5,6 of picture f-bbbbbb-22222222" });
  expect(points.note("c1")).toContain("2 pictures");
  expect(points.note("c1")).toContain("f-aaaaaa-11111111");
  expect(points.note("c2")).toBeUndefined();
  expect(points.remove("c1", first!.id)).toEqual([second]);
  for (let index = 1; index < MAX_POINTS; index++) points.add("c1", { kind: "screen", frameId: "f-cccccc-33333333", line: "the whole screen" });
  expect(() => points.add("c1", { kind: "screen", frameId: "f-cccccc-33333333", line: "x" })).toThrow(/at most 4/);
  expect(points.sent("c1")).toBe(true);
  expect(points.list("c1")).toEqual([]);
});
