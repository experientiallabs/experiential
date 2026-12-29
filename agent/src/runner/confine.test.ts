import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { confinedSpawnHook, confinementAvailable, confinementProfile, refusedShell, SANDBOX_EXEC } from "./confine.js";
import { localBashTool } from "./runner.js";

let work: string;
let outside: string;
beforeEach(() => {
  work = mkdtempSync(join(tmpdir(), "confine-work-"));
  // Outside every allowed place: not the folder, not a temporary folder.
  outside = join(process.cwd(), `.confine-outside-${process.pid}`);
  mkdirSync(outside, { recursive: true });
});
afterEach(() => { rmSync(work, { recursive: true, force: true }); rmSync(outside, { recursive: true, force: true }); });

/** Runs a command the way Pi's bash tool does after the spawn hook: `bash -c <command>` with the hook's env. */
function run(command: string, hook: ReturnType<typeof confinedSpawnHook>) {
  const context = hook({ command, cwd: work, env: { PATH: process.env.PATH ?? "/usr/bin:/bin" } });
  return spawnSync("/bin/bash", ["-c", context.command], { cwd: context.cwd, env: context.env, encoding: "utf8" });
}

describe("confinementProfile", () => {
  it("denies writes except the folder, temporary folders, devices and named files", () => {
    const profile = confinementProfile({ workDir: work, writableFiles: ["/var/log/x \"quoted\".log"] });
    expect(profile).toContain("(deny file-write*)");
    expect(profile).toContain(`(subpath "${realpathSync(work)}")`);
    expect(profile).toContain('(literal "/var/log/x \\"quoted\\".log")');
    expect(profile).toContain('(regex #"^/dev/")');
  });
});

describe.skipIf(!confinementAvailable())("on macOS with sandbox-exec", () => {
  it("lets a command write in the folder and refuses a write outside it", () => {
    const hook = confinedSpawnHook(confinementProfile({ workDir: work }));
    const inside = run("echo ok > inside.txt && cat inside.txt", hook);
    expect(inside.stdout.trim()).toBe("ok");
    const target = join(outside, "escape.txt");
    const escape = run(`echo nope > '${target}'`, hook);
    expect(escape.status).not.toBe(0);
    expect(escape.stderr).toMatch(/Operation not permitted/);
    expect(existsSync(target)).toBe(false);
    // Reading outside stays allowed, and so does a temporary file.
    expect(run(`cat '${join(process.cwd(), "package.json")}' > /dev/null && mktemp`, hook).status).toBe(0);
  });
});

describe("with a stand-in for sandbox-exec", () => {
  it("passes the profile and runs the command through it", () => {
    const stub = join(work, "sandbox-exec-stub");
    const seen = join(work, "seen-profile.txt");
    // A stand-in that records the profile it was given and runs the command unconfined.
    writeFileSync(stub, `#!/bin/sh\nprintf '%s' "$2" > '${seen}'\nshift 2\nexec "$@"\n`);
    chmodSync(stub, 0o755);
    expect(confinementAvailable(stub, "linux")).toBe(true);
    const result = run("echo hello", confinedSpawnHook(confinementProfile({ workDir: work }), stub));
    expect(result.stdout.trim()).toBe("hello");
    expect(readFileSync(seen, "utf8")).toContain(`(subpath "${realpathSync(work)}")`);
  });

  it("refuses commands when confinement is on but cannot run, never running them unconfined", async () => {
    expect(confinementAvailable(join(work, "missing"), "linux")).toBe(false);
    expect(confinementAvailable(SANDBOX_EXEC, "linux")).toBe(false);
    await expect(refusedShell.exec("touch x", work, { onData: () => {} })).rejects.toThrow(/no sandbox-exec/);
    const tool = localBashTool({ workDir: work, confineShell: { sandboxExec: join(work, "missing") } });
    expect(tool.name).toBe("bash");
  });
});
