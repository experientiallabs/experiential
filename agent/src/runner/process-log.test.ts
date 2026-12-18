import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { processLogPrefix } from "./runner.js";

it("records the shell's process group before each command, even with a quote in the path", async () => {
  const dir = await mkdtemp(join(tmpdir(), "it's-"));
  try {
    const log = join(dir, "processes.log");
    const pid = execFileSync("/bin/bash", ["-c", `${processLogPrefix(log)}\necho $$`], { encoding: "utf8" }).trim();
    expect((await readFile(log, "utf8")).trim()).toMatch(new RegExp(`^${pid} \\d+$`));
    // An unwritable log never fails the command.
    expect(execFileSync("/bin/bash", ["-c", `${processLogPrefix("/no/such/dir/x.log")}\necho ok`], { encoding: "utf8" }).trim()).toBe("ok");
  } finally { await rm(dir, { recursive: true, force: true }); }
});
