import { expect, it } from "vitest";
import { grantedCounts, SPRING_OPEN_MS } from "./FinderDepartments.js";
import type { Snapshot } from "./api.js";

it("counts only the granted skills still in the library, and springs a department open after 450 ms", () => {
  const item = (location: string, name: string) => ({ location, name }) as Snapshot["items"][number];
  const snapshot = { folders: [], undo: null, items: [item("library", "review"), item("library", "draft"), item("bot:x", "notes")], grants: { d1: ["review", "gone"], d2: ["notes"] } } as Snapshot;
  expect(grantedCounts(snapshot)).toEqual({ d1: 1, d2: 0 });
  expect(grantedCounts(null)).toEqual({});
  expect(SPRING_OPEN_MS).toBe(450);
});
