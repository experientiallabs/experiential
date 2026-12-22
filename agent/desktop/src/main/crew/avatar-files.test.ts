import { mkdtemp, readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { avatarsFromFiles, avatarsToFiles } from "./avatar-files.js";

const PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=";

it("a bot's picture is written once as a file, the roster keeps its name, and reading puts the picture back", async () => {
  const root = await mkdtemp(join(tmpdir(), "avatars-"));
  const bots = [{ id: "a", avatar: { kind: "image", dataUrl: PNG, shape: "rounded" } }, { id: "b", avatar: { kind: "image", dataUrl: PNG } }, { id: "c", avatar: { kind: "initial" } }];
  const stored = await avatarsToFiles(root, bots);
  expect(JSON.stringify(stored)).not.toContain("data:image");
  expect(stored[0]!.avatar).toEqual({ kind: "image", shape: "rounded", file: expect.stringMatching(/^[a-f0-9]{32}\.png$/) });
  expect(await readdir(join(root, "avatars"))).toHaveLength(1);
  const back = await avatarsFromFiles(root, { version: 1, bots: stored }) as { bots: typeof bots };
  expect(back.bots).toEqual(bots);
  // A missing file or a name that is not ours leaves the initial.
  const broken = await avatarsFromFiles(root, { bots: [{ id: "x", avatar: { kind: "image", file: "../roster.json" } }] }) as { bots: unknown[] };
  expect(broken.bots).toEqual([{ id: "x", avatar: { kind: "initial" } }]);
});
