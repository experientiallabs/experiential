import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { OPEN_TAB_SESSIONS, openTabSessionFiles, SessionLocks, sessionLockPath } from "./session-lock.js";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "exp-code-locks-"));
});
afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
  delete (process as unknown as Record<symbol, unknown>)[OPEN_TAB_SESSIONS];
});

describe("session locks with tabs", () => {
  it("keeps every session open in a tab claimed, and releases a closed tab's", () => {
    const locks = new SessionLocks(dir, () => 1);
    const [a, b, c] = ["a", "b", "c"].map((name) => join(dir, `${name}.jsonl`)) as [string, string, string];
    for (const file of [a, b, c]) expect(locks.claim(file)).toBeUndefined();
    (process as unknown as Record<symbol, () => string[]>)[OPEN_TAB_SESSIONS] = () => [b];
    locks.releaseAllBut([a, ...openTabSessionFiles()]);
    expect([a, b, c].map((file) => existsSync(sessionLockPath(dir, file)))).toEqual([true, true, false]);
    locks.release(b);
    expect([a, b].map((file) => existsSync(sessionLockPath(dir, file)))).toEqual([true, false]);
    locks.releaseAllBut(undefined);
    expect(existsSync(sessionLockPath(dir, a))).toBe(false);
  });
});
