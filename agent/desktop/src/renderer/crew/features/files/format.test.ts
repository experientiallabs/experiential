import { expect, it } from "vitest";
import { changedLine, describeActivity, formatSize, formatWhen } from "./format.js";

it("words sizes, times and who changed a file", () => {
  expect([formatSize(12), formatSize(2048), formatSize(30 * 1024), formatSize(3 * 1024 * 1024), formatSize(5 * 1024 ** 3)]).toEqual(["12 B", "2.0 KB", "30 KB", "3.0 MB", "5 GB"]);
  const now = Date.now();
  expect([formatWhen(now - 5_000, now), formatWhen(now - 5 * 60_000, now), formatWhen(now - 3 * 3_600_000, now)]).toEqual(["just now", "5 min ago", "3 h ago"]);
  const by = { kind: "bot" as const, id: "b", name: "Nova" };
  expect(changedLine({ path: "a", size: 1, modified: now, last: { action: "created", by, at: now } })).toBe("Made by Nova · just now");
  expect(changedLine({ path: "a", size: 1, modified: now, last: { action: "uploaded", by: { kind: "person" }, at: now } })).toBe("Uploaded by You · just now");
  expect(describeActivity({ id: "1", at: now, root: "team", path: "b.md", from: "a.md", action: "renamed", by: { kind: "person" } })).toBe("You renamed a.md to b.md");
  expect(describeActivity({ id: "1", at: now, root: "team", path: "c.md", action: "changed", by })).toBe("Nova changed c.md");
});
