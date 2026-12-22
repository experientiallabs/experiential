import { expect, it } from "vitest";
import type { FilesActivity } from "../../../../main/crew-features/files-types.js";
import { loggedPaths } from "./ChangedHere.js";

const entry = (path: string, at: number, extra: Partial<FilesActivity> = {}): FilesActivity =>
  ({ id: path + at, at, root: "bot:n", path, action: "created", by: { kind: "bot", id: "n", name: "Nova" }, conversationId: "c1", ...extra });

it("lists what a chat's runs created or changed by any means (a shell command too), newest first, once each", () => {
  expect(loggedPaths([
    entry("made-by-bash.csv", 3), entry("notes.md", 1), entry("notes.md", 4, { action: "changed" }),
    entry("gone.txt", 5, { action: "deleted" }), entry("other-chat.md", 6, { conversationId: "c2" }),
  ], "c1")).toEqual(["notes.md", "made-by-bash.csv"]);
});
