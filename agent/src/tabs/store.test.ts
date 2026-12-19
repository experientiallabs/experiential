import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { MAX_TABS } from "./model.js";
import { readResumeTabsSetting, restorableTabs, resumeTabsWanted, type StoredTab, TabStore, tabFilePath, takeResumeTabsFlag, writeResumeTabsSetting } from "./store.js";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "exp-code-tabs-"));
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

const me = { pid: 100, startedAt: 1, host: "here" };
const other = { pid: 200, startedAt: 2, host: "here" };

function session(name: string): string {
  const path = join(dir, `${name}.jsonl`);
  writeFileSync(path, "{}\n");
  return path;
}

function tab(id: string, file: string, extra: Partial<StoredTab> = {}): StoredTab {
  return { id, sessionFile: file, cwd: "/project", title: id, running: false, interrupted: false, ...extra };
}

describe("TabStore", () => {
  it("saves a folder's tabs and reopens them, marking a run that was going as interrupted", () => {
    const store = new TabStore({ dir, cwd: "/project", self: me, alive: () => false });
    expect(store.claim()).toEqual({ tabs: [] });
    const a = session("a");
    const b = session("b");
    store.save([tab("1", a), tab("2", b, { running: true })], "2");
    const next = new TabStore({ dir, cwd: "/project", self: { ...me, pid: 101 }, alive: () => false });
    const restored = next.claim();
    expect(restored).toEqual({ tabs: [tab("1", a), tab("2", b, { interrupted: true })], activeId: "2" });
    // Another folder has its own tabs.
    expect(new TabStore({ dir, cwd: "/elsewhere", self: me }).claim()).toEqual({ tabs: [] });
  });

  it("drops tabs whose session is gone and keeps at most the cap", () => {
    const files = Array.from({ length: MAX_TABS + 3 }, (_, index) => session(`s${index}`));
    const tabs = [tab("gone", join(dir, "missing.jsonl")), ...files.map((file, index) => tab(String(index), file))];
    const restored = restorableTabs({ version: 1, cwd: "/project", activeId: "gone", tabs, updatedAt: 0 });
    expect(restored.tabs).toHaveLength(MAX_TABS);
    expect(restored.tabs[0]!.id).toBe("0");
    expect(restored.activeId).toBe("0");
  });

  it("lets one live exp-code own a folder's tabs; a second one neither reopens nor saves them", () => {
    const first = new TabStore({ dir, cwd: "/project", self: other, alive: () => true });
    first.claim();
    first.save([tab("1", session("a"))], "1");
    const second = new TabStore({ dir, cwd: "/project", self: me, alive: () => true });
    expect(second.claim()).toEqual({ owner: other });
    second.save([], undefined);
    expect(JSON.parse(readFileSync(second.path, "utf8")).tabs).toHaveLength(1);
    // Once the owner quits (releases), the folder's tabs are free again.
    first.release([tab("1", session("a"))], "1");
    expect(new TabStore({ dir, cwd: "/project", self: me, alive: () => true }).claim()).toMatchObject({ activeId: "1" });
  });

  it("cleans up tab files that are empty, old, or not owned", () => {
    const store = new TabStore({ dir, cwd: "/project", self: me, alive: () => false, now: () => Date.now() });
    store.claim();
    const live = tabFilePath(dir, "/live");
    const empty = tabFilePath(dir, "/empty");
    const old = tabFilePath(dir, "/old");
    const file = session("kept");
    writeFileSync(live, JSON.stringify({ version: 1, cwd: "/live", tabs: [tab("1", file)], updatedAt: 0 }));
    writeFileSync(empty, JSON.stringify({ version: 1, cwd: "/empty", tabs: [tab("1", join(dir, "nope.jsonl"))], updatedAt: 0 }));
    writeFileSync(old, JSON.stringify({ version: 1, cwd: "/old", tabs: [tab("1", file)], updatedAt: 0 }));
    utimesSync(old, 0, 0);
    expect(store.cleanup()).toBe(2);
    expect([existsSync(live), existsSync(empty), existsSync(old), existsSync(store.path)]).toEqual([true, false, false, true]);
  });
});

describe("whether tabs reopen", () => {
  it("follows the flag, then EXP_CODE_RESUME_TABS, then the saved setting, else yes", () => {
    expect(resumeTabsWanted(undefined, {}, dir)).toBe(true);
    writeResumeTabsSetting(dir, false);
    expect(readResumeTabsSetting(dir)).toBe(false);
    expect(resumeTabsWanted(undefined, {}, dir)).toBe(false);
    expect(resumeTabsWanted(undefined, { EXP_CODE_RESUME_TABS: "1" }, dir)).toBe(true);
    expect(resumeTabsWanted(true, { EXP_CODE_RESUME_TABS: "0" }, dir)).toBe(true);
    expect(resumeTabsWanted(false, {}, join(dir, "none"))).toBe(false);
  });

  it("takes the flags out of the arguments, up to --", () => {
    expect(takeResumeTabsFlag(["--no-resume-tabs", "-c"])).toEqual({ args: ["-c"], flag: false });
    expect(takeResumeTabsFlag(["--resume-tabs", "--", "--no-resume-tabs"])).toEqual({ args: ["--", "--no-resume-tabs"], flag: true });
    expect(takeResumeTabsFlag(["hi"])).toEqual({ args: ["hi"] });
  });

  it("ignores a damaged tab file", () => {
    mkdirSync(dir, { recursive: true });
    writeFileSync(tabFilePath(dir, "/project"), "{not json");
    expect(new TabStore({ dir, cwd: "/project", self: me }).claim()).toEqual({ tabs: [] });
  });
});
