import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { replayStep } from "./replay.js";

let dir = "";
afterEach(async () => { if (dir) await rm(dir, { recursive: true, force: true }); });

it("writes a file and runs a command in the chat's folder, with the inputs as variables (GP-21)", async () => {
  dir = await mkdtemp(join(tmpdir(), "crew-replay-"));
  expect(await replayStep({ kind: "file", path: "notes/a.md", content: "# A\n" }, dir)).toMatchObject({ ok: true });
  expect(await readFile(join(dir, "notes/a.md"), "utf8")).toBe("# A\n");
  expect(await replayStep({ kind: "shell", command: "echo \"$who\" && cat notes/a.md", env: { who: "Ana" }, timeoutSeconds: 10 }, dir)).toMatchObject({ ok: true, output: "Ana\n# A" });
  expect(await replayStep({ kind: "shell", command: "exit 3", env: {}, timeoutSeconds: 10 }, dir)).toMatchObject({ ok: false, error: "Exited with 3" });
  await expect(replayStep({ kind: "file", path: "../escape.md", content: "x" }, dir)).rejects.toThrow(/outside the chat's folder/);
});
