/**
 * Saved tabs: `<EXP_CODE_HOME>/tabs/<digest of the folder>.json`, one file per folder exp-code was
 * started in, listing that window's tabs (session file, folder, title, whether a run was going)
 * and which one was in front. The next exp-code started in the same folder reopens them.
 *
 * - A tab whose run was still going when the file was last written (exp-code quit or crashed
 *   during it) comes back marked interrupted. Nothing is run again.
 * - One exp-code owns a folder's tabs at a time: a second one started in the same folder while
 *   the first is open does not reopen or save them (it would fight over the same sessions).
 * - At most {@link MAX_TABS} tabs are kept, tabs whose session file is gone are dropped, and tab
 *   files untouched for {@link TAB_FILE_MAX_AGE_DAYS} days, or beyond the newest
 *   {@link MAX_TAB_FILES}, are removed.
 * - `tabs/config.json` holds `resumeTabs` (whether to reopen tabs; `/tabs restore on|off`).
 */

import { createHash, randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { hostname } from "node:os";
import { join, resolve } from "node:path";
import { holderAlive, processStartTime } from "../cli/session-lock.js";
import { MAX_TABS } from "./model.js";

export const TAB_FILE_MAX_AGE_DAYS = 30;
export const MAX_TAB_FILES = 200;

/** One saved tab. */
export interface StoredTab {
  id: string;
  sessionFile: string;
  cwd: string;
  title: string;
  /** A run was going when this was written. */
  running: boolean;
  /** Its last run was cut short; shown until you send it something. */
  interrupted: boolean;
}

/** Who has a folder's tabs open. */
export interface TabOwner {
  pid: number;
  startedAt: number;
  host: string;
}

/** A folder's saved tabs. */
export interface StoredTabSet {
  version: 1;
  cwd: string;
  activeId?: string;
  tabs: StoredTab[];
  owner?: TabOwner;
  updatedAt: number;
}

export interface TabStoreOptions {
  /** `<EXP_CODE_HOME>/tabs`. */
  dir: string;
  /** The folder exp-code was started in. */
  cwd: string;
  /** Whether an owner process is still running (tests). */
  alive?: (owner: TabOwner) => boolean;
  /** This process (tests). */
  self?: TabOwner;
  now?: () => number;
  /** Whether a session file still exists (tests). */
  exists?: (path: string) => boolean;
}

function atomicWrite(path: string, text: string): void {
  const temporary = `${path}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
  writeFileSync(temporary, text, { mode: 0o600 });
  renameSync(temporary, path);
}

/** The file of a folder's tabs. */
export function tabFilePath(dir: string, cwd: string): string {
  return join(dir, `${createHash("sha256").update(resolve(cwd)).digest("hex").slice(0, 24)}.json`);
}

/** A saved tab set read from disk, checked; undefined when it is not one. */
export function parseTabSet(value: unknown): StoredTabSet | undefined {
  if (value === null || typeof value !== "object") return undefined;
  const set = value as Record<string, unknown>;
  if (set.version !== 1 || typeof set.cwd !== "string" || !Array.isArray(set.tabs)) return undefined;
  const tabs: StoredTab[] = [];
  for (const entry of set.tabs) {
    const tab = entry as Record<string, unknown>;
    if (tab === null || typeof tab !== "object" || typeof tab.id !== "string" || typeof tab.sessionFile !== "string" || typeof tab.cwd !== "string") continue;
    tabs.push({ id: tab.id, sessionFile: tab.sessionFile, cwd: tab.cwd, title: typeof tab.title === "string" ? tab.title : "", running: tab.running === true, interrupted: tab.interrupted === true });
  }
  const owner = set.owner as TabOwner | undefined;
  return {
    version: 1,
    cwd: set.cwd,
    ...(typeof set.activeId === "string" ? { activeId: set.activeId } : {}),
    tabs,
    ...(owner !== undefined && typeof owner === "object" && typeof owner.pid === "number" ? { owner: { pid: owner.pid, startedAt: Number(owner.startedAt), host: String(owner.host) } } : {}),
    updatedAt: typeof set.updatedAt === "number" ? set.updatedAt : 0
  };
}

/**
 * What to reopen from a saved set: tabs whose session file still exists, at most {@link MAX_TABS},
 * with a run that was going marked interrupted.
 */
export function restorableTabs(set: StoredTabSet, exists: (path: string) => boolean = existsSync): { tabs: StoredTab[]; activeId?: string } {
  const tabs = set.tabs
    .filter((tab) => exists(tab.sessionFile))
    .slice(0, MAX_TABS)
    .map((tab) => ({ ...tab, interrupted: tab.interrupted || tab.running, running: false }));
  const activeId = tabs.some((tab) => tab.id === set.activeId) ? set.activeId : tabs[0]?.id;
  return { tabs, ...(activeId === undefined ? {} : { activeId }) };
}

/** One folder's saved tabs. */
export class TabStore {
  readonly path: string;
  private readonly options: TabStoreOptions;
  private readonly self: TabOwner;
  /** Whether this process may write the folder's tabs (it owns them). */
  owned = false;

  constructor(options: TabStoreOptions) {
    this.options = options;
    this.path = tabFilePath(options.dir, options.cwd);
    this.self = options.self ?? { pid: process.pid, startedAt: processStartTime(process.pid) ?? Math.round(Date.now() - process.uptime() * 1000), host: hostname() };
  }

  private now(): number {
    return (this.options.now ?? Date.now)();
  }

  load(): StoredTabSet | undefined {
    try {
      return parseTabSet(JSON.parse(readFileSync(this.path, "utf8")));
    } catch {
      return undefined;
    }
  }

  /** The live process other than this one that has the folder's tabs open, if any. */
  otherOwner(set: StoredTabSet | undefined = this.load()): TabOwner | undefined {
    const owner = set?.owner;
    if (owner === undefined) return undefined;
    if (owner.pid === this.self.pid && owner.host === this.self.host) return undefined;
    const alive = this.options.alive ?? ((candidate: TabOwner) => holderAlive({ ...candidate, sessionFile: "", since: 0 }));
    return alive(owner) ? owner : undefined;
  }

  /**
   * Take the folder's tabs for this process. Returns what to reopen, or the other owner when
   * another exp-code has them open (this process then neither reopens nor saves tabs).
   */
  claim(): { owner: TabOwner } | { tabs: StoredTab[]; activeId?: string } {
    const set = this.load();
    const other = this.otherOwner(set);
    if (other !== undefined) return { owner: other };
    this.owned = true;
    const restored = set === undefined ? { tabs: [] } : restorableTabs(set, this.options.exists);
    this.save(restored.tabs, restored.activeId);
    return restored;
  }

  /** Save this window's tabs (only when this process owns the folder's tabs). */
  save(tabs: StoredTab[], activeId: string | undefined): void {
    if (!this.owned) return;
    mkdirSync(this.options.dir, { recursive: true, mode: 0o700 });
    const set: StoredTabSet = {
      version: 1,
      cwd: resolve(this.options.cwd),
      ...(activeId === undefined ? {} : { activeId }),
      tabs: tabs.slice(0, MAX_TABS),
      owner: this.self,
      updatedAt: this.now()
    };
    atomicWrite(this.path, `${JSON.stringify(set, null, 2)}\n`);
  }

  /** Save the tabs one last time and give up ownership (exp-code is quitting). */
  release(tabs: StoredTab[], activeId: string | undefined): void {
    if (!this.owned) return;
    this.save(tabs, activeId);
    const set = this.load();
    if (set !== undefined) atomicWrite(this.path, `${JSON.stringify({ ...set, owner: undefined }, null, 2)}\n`);
    this.owned = false;
  }

  /**
   * Remove tab files of other folders that are old, empty, or beyond the newest
   * {@link MAX_TAB_FILES}. Files another live process owns are kept.
   */
  cleanup(): number {
    let names: string[];
    try {
      names = readdirSync(this.options.dir).filter((name) => /^[0-9a-f]{24}\.json$/.test(name));
    } catch {
      return 0;
    }
    const cutoff = this.now() - TAB_FILE_MAX_AGE_DAYS * 86_400_000;
    const files = names
      .map((name) => {
        const path = join(this.options.dir, name);
        let mtime = 0;
        try {
          mtime = statSync(path).mtimeMs;
        } catch {
          // Gone already.
        }
        return { path, mtime };
      })
      .sort((a, b) => b.mtime - a.mtime);
    let removed = 0;
    files.forEach((file, index) => {
      if (file.path === this.path) return;
      let set: StoredTabSet | undefined;
      try {
        set = parseTabSet(JSON.parse(readFileSync(file.path, "utf8")));
      } catch {
        set = undefined;
      }
      if (set !== undefined && this.otherOwner(set) !== undefined) return;
      const exists = this.options.exists ?? existsSync;
      const empty = set === undefined || set.tabs.every((tab) => !exists(tab.sessionFile));
      if (empty || file.mtime < cutoff || index >= MAX_TAB_FILES) {
        rmSync(file.path, { force: true });
        removed += 1;
      }
    });
    return removed;
  }
}

/** Whether tabs reopen: `resumeTabs` in `<dir>/config.json`, default on. */
export function readResumeTabsSetting(dir: string): boolean | undefined {
  try {
    const value = (JSON.parse(readFileSync(join(dir, "config.json"), "utf8")) as { resumeTabs?: unknown }).resumeTabs;
    return typeof value === "boolean" ? value : undefined;
  } catch {
    return undefined;
  }
}

export function writeResumeTabsSetting(dir: string, resumeTabs: boolean): void {
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  atomicWrite(join(dir, "config.json"), `${JSON.stringify({ resumeTabs }, null, 2)}\n`);
}

/**
 * Whether this start reopens the folder's tabs: `--resume-tabs` / `--no-resume-tabs`, else
 * EXP_CODE_RESUME_TABS (`0`/`1`), else the saved setting, else yes.
 */
export function resumeTabsWanted(flag: boolean | undefined, env: NodeJS.ProcessEnv, dir: string): boolean {
  if (flag !== undefined) return flag;
  const fromEnv = env.EXP_CODE_RESUME_TABS?.trim().toLowerCase();
  if (fromEnv !== undefined && fromEnv !== "") return !["0", "false", "off", "no"].includes(fromEnv);
  return readResumeTabsSetting(dir) ?? true;
}

/** Take `--resume-tabs` / `--no-resume-tabs` out of the arguments (the agent does not know them). */
export function takeResumeTabsFlag(args: string[]): { args: string[]; flag?: boolean } {
  let flag: boolean | undefined;
  const rest: string[] = [];
  for (const [index, arg] of args.entries()) {
    if (arg === "--") {
      rest.push(...args.slice(index));
      break;
    }
    if (arg === "--resume-tabs") flag = true;
    else if (arg === "--no-resume-tabs") flag = false;
    else rest.push(arg);
  }
  return { args: rest, ...(flag === undefined ? {} : { flag }) };
}
