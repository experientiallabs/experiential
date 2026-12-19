/**
 * Tabs end to end: the built CLI in a real pseudo-terminal against the local fake gateway. Two
 * tabs, a run that keeps going in a background tab while the front one works, a question from a
 * background tab that waits for it, and the tabs reopening (with an interrupted run marked) after
 * exp-code quits.
 */

import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { type FakeGateway, startFakeGateway } from "../testing/fake-gateway.js";
import { findPython, pause, Terminal } from "../testing/pty.js";

const packageDir = fileURLToPath(new URL("../..", import.meta.url));
// A build of its own, so this file never races the other end-to-end builds.
const outDir = join(packageDir, ".e2e-dist-tabs");
const python = findPython();

let root: string;
let gateway: FakeGateway;

beforeAll(async () => {
  if (python === undefined) return;
  execFileSync(process.execPath, [join(packageDir, "node_modules", "typescript", "bin", "tsc"), "-p", join(packageDir, "tsconfig.build.json"), "--outDir", outDir], { stdio: "inherit" });
  root = mkdtempSync(join(tmpdir(), "exp-code-tabs-e2e-"));
  gateway = await startFakeGateway();
}, 120_000);

afterAll(async () => {
  if (python === undefined) return;
  await gateway.close();
  rmSync(root, { recursive: true, force: true });
  rmSync(outDir, { recursive: true, force: true });
});

function fresh(): { env: NodeJS.ProcessEnv; project: string; home: string } {
  const home = mkdtempSync(join(root, "home-"));
  const project = mkdtempSync(join(home, "project-"));
  const env = { PATH: process.env.PATH, HOME: home, EXP_CODE_HOME: join(home, ".exp-code"), EXP_GATEWAY_KEY: "k", EXP_CODE_BASE_URL: gateway.baseUrl, TERM: "xterm-256color", PI_OFFLINE: "1" };
  return { env, project, home };
}

const ALT = (key: string) => `\x1b${key}`;

/** The saved tabs of a home (one folder). */
function savedTabs(home: string): { activeId?: string; tabs: { id: string; title: string; interrupted: boolean; sessionFile: string }[] } {
  const dir = join(home, ".exp-code", "tabs");
  const file = readdirSync(dir).find((name) => /^[0-9a-f]{24}\.json$/.test(name))!;
  return JSON.parse(readFileSync(join(dir, file), "utf8"));
}

describe.skipIf(python === undefined)("tabs in the terminal UI", () => {
  it("keeps a background run going, takes input in the front tab, and reopens both tabs marked interrupted", async () => {
    const { env, project, home } = fresh();
    gateway.script([{ text: "first tab answer" }]);
    let terminal = new Terminal(join(outDir, "cli.js"), env, project);
    try {
      await terminal.waitForText("fake-model");
      await terminal.type("hello one");
      terminal.send("\r");
      let seen = await terminal.waitForText("first tab answer");

      // A second tab: its own session.
      terminal.send(ALT("t"));
      seen = await terminal.waitForText("Alt+T new", seen);
      // A slow reply in tab 2, then back to tab 1 while it runs.
      gateway.script([{ text: "slow second answer", delayMs: 4000 }, { text: "quick reply in tab one" }]);
      await terminal.type("hello two");
      terminal.send("\r");
      await pause(600);
      terminal.send(ALT(","));
      await pause(400);
      await terminal.type("again one");
      terminal.send("\r");
      seen = await terminal.waitForText("quick reply in tab one", seen);
      // Tab 2's reply arrived in the background; switching shows it.
      await pause(4500);
      terminal.send(ALT("."));
      await terminal.waitForText("slow second answer", seen);

      // Quit while a third run is going in the background: it is marked interrupted.
      gateway.script([{ text: "never seen", delayMs: 20_000 }]);
      await terminal.type("long job");
      terminal.send("\r");
      await pause(800);
      terminal.send(ALT(","));
      await pause(400);
      terminal.send("/quit\r");
      await terminal.exited;
    } finally {
      terminal.kill();
    }

    const saved = savedTabs(home);
    expect(saved.tabs).toHaveLength(2);
    expect(saved.tabs.find((tab) => tab.title.includes("hello two"))?.interrupted).toBe(true);
    expect(saved.tabs.find((tab) => tab.title.includes("hello one"))?.interrupted).toBe(false);

    // The next start in the folder reopens both, the interrupted one marked and not re-run.
    const before = gateway.completions().length;
    terminal = new Terminal(join(outDir, "cli.js"), env, project);
    try {
      await terminal.waitForText("Reopened 2 tabs");
      await terminal.waitForText("again one");
      terminal.send(ALT("2"));
      await terminal.waitForText("was interrupted when exp-code closed");
      await terminal.waitForText("long job");
      await pause(500);
      expect(gateway.completions().length).toBe(before);
      terminal.send("/quit\r");
      await terminal.exited;
    } finally {
      terminal.kill();
    }

    // --no-resume-tabs starts with one new tab.
    terminal = new Terminal(join(outDir, "cli.js"), env, project, ["--no-resume-tabs"]);
    try {
      await terminal.waitForText("fake-model");
      await pause(500);
      expect(terminal.screen()).not.toContain("Reopened");
      terminal.send("/quit\r");
      await terminal.exited;
    } finally {
      terminal.kill();
    }
  }, 120_000);
  it("holds a background tab's question until you switch to it", async () => {
    const { env, project } = fresh();
    const terminal = new Terminal(join(outDir, "cli.js"), env, project);
    try {
      await terminal.waitForText("[Skills]");
      // The tab keys work once startup is done.
      await pause(800);
      terminal.send(ALT("t"));
      let seen = await terminal.waitForText("Alt+T new");
      gateway.script([{ calls: [{ name: "ask_user", arguments: { question: "Pick a colour please", options: ["red", "blue"] } }], delayMs: 1500 }, { text: "you picked it" }]);
      await terminal.type("ask me");
      terminal.send("\r");
      await pause(300);
      terminal.send(ALT("1"));
      seen = await terminal.waitForText("is waiting for your answer: Alt+2", seen);
      await pause(300);
      expect(terminal.screen().slice(seen)).not.toContain("Pick a colour please");
      terminal.send(ALT("2"));
      seen = await terminal.waitForText("Pick a colour please", seen);
      await pause(300);
      terminal.send("\r");
      await terminal.waitForText("you picked it", seen);
      terminal.send("/quit\r");
      await terminal.exited;
    } finally {
      terminal.kill();
    }
  }, 60_000);
});
