import { mkdtemp, readFile, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { localDay, redactSecrets, teamFilesDir, writeTextAtomic } from "./knowledge-io.js";

describe("knowledge io", () => {
  it("writes owner-only files atomically, making folders", async () => {
    const root = await mkdtemp(join(tmpdir(), "crew-kio-"));
    const path = join(root, "a", "b", "MEMORY.md");
    await writeTextAtomic(path, "hello\n");
    await writeTextAtomic(path, "again\n");
    expect(await readFile(path, "utf8")).toBe("again\n");
    expect((await stat(path)).mode & 0o777).toBe(0o600);
  });

  it("redacts keys, tokens and passwords", () => {
    const text = "key xpl_abcdef123456 and sk-proj-ABCDEFGHIJKLMNOPQRST and ghp_ABCDEFGHIJKLMNOPQRSTUV, password: hunter2";
    const redacted = redactSecrets(text);
    expect(redacted).not.toMatch(/xpl_abcdef|sk-proj|ghp_|hunter2/);
    expect(redacted).toContain("password: [redacted]");
    expect(redactSecrets("Prefers short answers.")).toBe("Prefers short answers.");
  });

  it("names the team folder and the local day", () => {
    expect(teamFilesDir({ dataDir: "/data/crew/memory" })).toBe("/data/crew/files/team");
    expect(localDay(new Date(2026, 0, 5))).toBe("2026-01-05");
  });
});
