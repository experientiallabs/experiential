import { expect, it } from "vitest";
import type { Turn } from "../../../shared.js";
import { changedPaths } from "../features/files/ChangedHere.js";
import { addPagePick, pagePicks } from "../browser/picks.js";
import { routineSurface } from "./Routines.js";

it("a routine runs where its chat works and never moves to another computer", () => {
  expect(routineSurface("sandbox", null)).toBe("sandbox");
  expect(routineSurface("mac", { place: "sandbox", by: "user" })).toBe("sandbox");
  expect(routineSurface("auto", { place: "mac", by: "bot" })).toBe("mac");
  expect(routineSurface("auto", null)).toBe("pick");
  expect(routineSurface("off", null)).toBe("off");
});

it("lists the files a chat wrote or edited, newest first, once each", () => {
  const turn = (index: number, calls: [string, string][]) => ({ id: `r${index}`, index, events: calls.map(([name, path], n) => ({ type: "tool_start", seq: n, ts: n, id: `t${index}-${n}`, name, args: { path } })) }) as unknown as Turn;
  expect(changedPaths([turn(0, [["write", "a.md"], ["read", "x.md"], ["edit", "b.md"]]), turn(1, [["write", "a.md"], ["write", "c.md"]])])).toEqual(["c.md", "a.md", "b.md"]);
});

it("keeps at most four page picks per chat", () => {
  const chat = { kind: "bot" as const, id: "b-picks" };
  for (let n = 0; n < 6; n += 1) addPagePick(chat, { spot: n % 2 === 0, text: `pick ${n}` });
  expect(pagePicks().filter((pick) => pick.chatKey === "bot:b-picks").map((pick) => pick.text)).toEqual(["pick 2", "pick 3", "pick 4", "pick 5"]);
});
