import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { mayOpenTerminalUi } from "../cli/early-input.js";
import { SUBCOMMANDS, unknownSubcommandMessage } from "../cli/run.js";
import { executeCronCommand, parseAddArgs, splitWords } from "./command.js";
import { agentFiles, agentLabel, type Exec, installAgent, launchdPlist, systemdUnits, uninstallAgent } from "./install.js";
import { CronStore } from "./store.js";

let dir: string;
let store: CronStore;
let lines: string[];
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "exp-code-cron-cmd-"));
  store = new CronStore({ dir: join(dir, "crons") });
  lines = [];
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

const run = (...words: string[]) => executeCronCommand(words, { store, cwd: dir, out: (line) => lines.push(line), now: () => Date.parse("2026-12-14T08:00:00Z") });

describe("splitWords", () => {
  it("splits like a shell, keeping quoted words whole", () => {
    expect(splitWords(`add "every weekday at 9" "Summarize yesterday's commits" --allow bash,edit`)).toEqual(["add", "every weekday at 9", "Summarize yesterday's commits", "--allow", "bash,edit"]);
    expect(splitWords(`add '0 9 * * *' 'say "hi"'`)).toEqual(["add", "0 9 * * *", 'say "hi"']);
    expect(splitWords(`add "a \\"b\\"" c\\ d`)).toEqual(["add", 'a "b"', "c d"]);
    expect(() => splitWords(`add "open`)).toThrow(/not closed/);
  });
});

describe("parseAddArgs", () => {
  it("takes the last word as the prompt and the words before it as the schedule", () => {
    expect(parseAddArgs(["0", "9", "*", "*", "1-5", "Summarize", "--model", "experiential/m", "--budget", "$0.50", "--max-turns", "5"])).toMatchObject({
      schedule: "0 9 * * 1-5",
      prompt: "Summarize",
      options: { model: "m", budget: 0.5, maxTurns: 5 }
    });
    expect(() => parseAddArgs(["@daily"])).toThrow(/Usage/);
    expect(() => parseAddArgs(["@daily", "x", "--budget", "0"])).toThrow(/--budget/);
    expect(() => parseAddArgs(["@daily", "x", "--frobnicate"])).toThrow(/Unknown option/);
  });
});

describe("the cron commands", () => {
  it("adds, lists, pauses, resumes and removes a cron", async () => {
    expect(await run("add", "every weekday at 9", "Summarize yesterday's commits", "--tz", "America/New_York", "--allow", "bash", "--cwd", "sub")).toBe(0);
    const [job] = store.list();
    expect(job).toMatchObject({ schedule: "0 9 * * 1-5", timeZone: "America/New_York", prompt: "Summarize yesterday's commits", cwd: join(dir, "sub"), allowTools: ["bash"], budgetUsd: 1 });
    expect(lines.join("\n")).toContain("Every weekday at 9 AM");
    lines = [];
    expect(await run("list")).toBe(0);
    expect(lines.join("\n")).toMatch(/next (today|tomorrow|Mon) 9:00 AM; never ran/);
    expect(await run("pause", job!.id)).toBe(0);
    expect(store.get(job!.id)?.paused).toBe(true);
    expect(await run("resume", job!.id)).toBe(0);
    // Times that passed while it was paused are not caught up.
    expect(store.state(job!.id).lastSlot).toBe(Date.parse("2026-12-14T08:00:00Z"));
    expect(await run("remove", job!.id)).toBe(0);
    expect(store.list()).toEqual([]);
  });

  it("refuses bad input with a message, not a stack trace", async () => {
    expect(await run("add", "every blursday at 9", "x")).toBe(1);
    expect(lines.at(-1)).toMatch(/^exp-code cron: Could not read/);
    expect(await run("pause", "nope")).toBe(1);
    expect(lines.at(-1)).toContain("No cron nope");
    expect(await run("frobnicate")).toBe(2);
    expect(await run("add", "@daily", "x", "--tz", "Nowhere/Land")).toBe(1);
  });

  it("shows a cron's log with status, cost and the transcript to open", async () => {
    await run("add", "@daily", "x");
    const [job] = store.list();
    store.log(job!.id, { kind: "missed", at: 1, count: 3, slots: [] });
    store.log(job!.id, { kind: "run", at: 2, slot: 2, trigger: "schedule", startedAt: 0, endedAt: 4000, status: "budget", costUsd: 1.02, turns: 7, sessionFile: "/s/x.jsonl", error: "Stopped after spending $1.02", summary: "Partial report" });
    lines = [];
    expect(await run("logs", job!.id, "-n", "5")).toBe(0);
    const text = lines.join("\n");
    expect(text).toContain("missed 3 earlier times");
    expect(text).toContain("run budget in 4s, 7 model calls, $1.02");
    expect(text).toContain("transcript: exp-code --session /s/x.jsonl");
  });
});

describe("the background agent", () => {
  const calls: string[][] = [];
  const exec: Exec = async (command, args) => {
    calls.push([command, ...args]);
    return { code: 0, stdout: "", stderr: "" };
  };
  beforeEach(() => {
    calls.length = 0;
  });

  it("writes a launchd agent that runs cron tick every minute, without any key", async () => {
    const env = { EXP_CODE_HOME: join(dir, "home"), EXP_API_KEY: "xpl_secret", EXP_CODE_BASE_URL: "http://127.0.0.1:9/v1", PATH: "/usr/bin" };
    const lines = await installAgent({ env, home: join(dir, "home"), userHome: dir, platform: "darwin", node: "/n/node", script: "/s/cli.js", uid: 501, exec });
    const [plist] = agentFiles({ env, home: "", userHome: dir, platform: "darwin" })!.files;
    const text = readFileSync(plist!, "utf8");
    expect(text).toContain("<string>/n/node</string>\n      <string>/s/cli.js</string>\n      <string>cron</string>\n      <string>tick</string>");
    expect(text).toContain("<key>StartInterval</key>\n    <integer>60</integer>");
    expect(text).toContain("EXP_CODE_BASE_URL");
    expect(text).not.toContain("xpl_secret");
    expect(calls).toEqual([
      ["launchctl", "bootout", `gui/501/${agentLabel(env)}`],
      ["launchctl", "bootstrap", "gui/501", plist!]
    ]);
    expect(lines[0]).toContain("every minute");
    await uninstallAgent({ env, home: "", userHome: dir, platform: "darwin", uid: 501, exec });
    expect(calls.at(-1)).toEqual(["launchctl", "bootout", `gui/501/${agentLabel(env)}`]);
  });

  it("writes a systemd user timer on Linux", async () => {
    const env = { XDG_CONFIG_HOME: join(dir, "config") };
    await installAgent({ env, home: join(dir, "home"), userHome: dir, platform: "linux", node: "/n/node", script: "/s/cli.js", exec });
    expect(calls).toEqual([
      ["systemctl", "--user", "daemon-reload"],
      ["systemctl", "--user", "enable", "--now", "exp-code-cron.timer"]
    ]);
    const units = systemdUnits("/n/node", "/s/cli.js", { PATH: "/bin" }, "/l.log");
    expect(units.service).toContain('ExecStart="/n/node" "/s/cli.js" cron tick');
    expect(units.timer).toContain("OnUnitActiveSec=1min");
    await expect(installAgent({ env, home: dir, platform: "win32", exec })).rejects.toThrow(/supports macOS/);
  });

  it("names the agent per exp-code home and escapes the property list", () => {
    expect(agentLabel({})).toBe("ai.experiential.exp-code.cron");
    expect(agentLabel({ EXP_CODE_HOME: "/a" })).not.toBe(agentLabel({ EXP_CODE_HOME: "/b" }));
    expect(launchdPlist("l", "/a&b", "/c", {}, "/d")).toContain("/a&amp;b");
  });
});

describe("the cron subcommand", () => {
  it("is registered like crew: a command, never a prompt, never the terminal UI", () => {
    expect(SUBCOMMANDS).toContain("cron");
    expect(unknownSubcommandMessage(["cron", "list"])).toBeUndefined();
    expect(mayOpenTerminalUi(["cron", "list"], { isTTY: true }, { isTTY: true })).toBe(false);
  });
});
