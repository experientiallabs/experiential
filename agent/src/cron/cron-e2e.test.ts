/**
 * Crons end to end with the built CLI against the local fake gateway: `exp-code cron add`, `list`,
 * `tick` (what the background agent runs) and `logs`; and a due cron running in an open terminal
 * UI's crons tab.
 */

import { execFile, execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { type FakeGateway, startFakeGateway } from "../testing/fake-gateway.js";
import { findPython, pause, Terminal } from "../testing/pty.js";

const packageDir = fileURLToPath(new URL("../..", import.meta.url));
// A build of its own, so this file never races the other end-to-end builds.
const outDir = join(packageDir, ".e2e-dist-cron");
const cli = join(outDir, "cli.js");
const python = findPython();

let root: string;
let gateway: FakeGateway;

beforeAll(async () => {
  execFileSync(process.execPath, [join(packageDir, "node_modules", "typescript", "bin", "tsc"), "-p", join(packageDir, "tsconfig.build.json"), "--outDir", outDir], { stdio: "inherit" });
  root = mkdtempSync(join(tmpdir(), "exp-code-cron-e2e-"));
  gateway = await startFakeGateway();
}, 120_000);

afterAll(async () => {
  await gateway.close();
  rmSync(root, { recursive: true, force: true });
  rmSync(outDir, { recursive: true, force: true });
});

function fresh(): { env: NodeJS.ProcessEnv; project: string; home: string } {
  const home = mkdtempSync(join(root, "home-"));
  const project = join(home, "project");
  mkdirSync(project);
  const env = { PATH: process.env.PATH, HOME: home, EXP_CODE_HOME: join(home, ".exp-code"), EXP_GATEWAY_KEY: "k", EXP_CODE_BASE_URL: gateway.baseUrl, TERM: "xterm-256color", PI_OFFLINE: "1", TZ: "UTC" };
  return { env, project, home };
}

function run(args: string[], env: NodeJS.ProcessEnv, cwd: string): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolve) => {
    const child = execFile(process.execPath, [cli, ...args], { cwd, env, timeout: 60_000 }, (error, stdout, stderr) =>
      resolve({ code: error ? (typeof error.code === "number" ? error.code : 1) : 0, stdout, stderr })
    );
    child.stdin?.end();
  });
}

/** Move every cron's creation two days back, so its last two scheduled times have passed. */
function backdate(home: string): string {
  const dir = join(home, ".exp-code", "crons", "jobs");
  const [name] = readdirSync(dir);
  const path = join(dir, name!);
  const job = JSON.parse(readFileSync(path, "utf8"));
  writeFileSync(path, JSON.stringify({ ...job, createdAt: Date.now() - 2 * 86_400_000 - 60_000 }));
  return job.id as string;
}

describe("exp-code cron", () => {
  it("adds, lists, ticks and logs a cron", async () => {
    const { env, project, home } = fresh();
    const added = await run(["cron", "add", "every day at 9", "Summarize the repository", "--budget", "0.25"], env, project);
    expect(added.code).toBe(0);
    expect(added.stdout).toContain("Every day at 9 AM");
    const id = backdate(home);

    const listed = await run(["cron", "list"], env, project);
    expect(listed.stdout).toContain(`${id}  Every day at 9 AM (0 9 * * *, UTC)`);
    expect(listed.stdout).toContain("budget $0.25");

    gateway.script([{ text: "The repository summary." }]);
    const before = gateway.completions().length;
    const ticked = await run(["cron", "tick"], env, project);
    expect(ticked.code).toBe(0);
    expect(ticked.stdout).toContain(`cron ${id}: done`);
    expect(ticked.stdout).toContain("1 earlier time(s) missed");
    expect(gateway.completions().length - before).toBe(1);

    // A second tick finds nothing due.
    expect((await run(["cron", "tick"], env, project)).stdout).toBe("");
    expect(gateway.completions().length - before).toBe(1);

    const logs = await run(["cron", "logs", id], env, project);
    expect(logs.stdout).toContain("missed 1 earlier time");
    expect(logs.stdout).toContain("run done");
    expect(logs.stdout).toContain("The repository summary.");
    const transcript = /transcript: exp-code --session (\S+)/.exec(logs.stdout)?.[1];
    expect(readFileSync(transcript!, "utf8")).toContain("The repository summary.");

    expect((await run(["cron", "frobnicate"], env, project)).code).toBe(2);
    expect((await run(["cron", "remove", id], env, project)).code).toBe(0);
  }, 60_000);

  it.skipIf(python === undefined)("runs a due cron in an open terminal UI's crons tab", async () => {
    const { env, project, home } = fresh();
    expect((await run(["cron", "add", "@daily", "Report the status"], env, project)).code).toBe(0);
    const id = backdate(home);
    gateway.script([{ text: "Status report from the cron." }]);
    const terminal = new Terminal(cli, env, project);
    try {
      await terminal.waitForText("[Skills]");
      // The scheduler's first check comes a few seconds after start; the crons tab appears.
      let seen = await terminal.waitForText(`cron ${id}`);
      await pause(1500);
      terminal.send("\x1b2");
      seen = await terminal.waitForText("Status report from the cron.", seen);
      // The crons tab takes no input.
      await terminal.type("hello");
      terminal.send("\r");
      await terminal.waitForText("takes no input", seen);
      terminal.send("\x1b1");
      await pause(300);
      terminal.send("/quit\r");
      await terminal.exited;
    } finally {
      terminal.kill();
    }
    const logs = await run(["cron", "logs", id], env, project);
    expect(logs.stdout).toContain("run done");
  }, 60_000);
});
