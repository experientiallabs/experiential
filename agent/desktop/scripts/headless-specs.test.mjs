// Every Playwright spec launches the app headless (EXP_CODE_DESKTOP_HEADLESS=1, src/main/desktop-headless.ts):
// a spec that builds its own launch environment must pass the variable, or its windows show and take focus.
import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";

const tests = join(import.meta.dirname, "..", "tests");

test("every spec or helper that launches the app passes EXP_CODE_DESKTOP_HEADLESS", async () => {
  const missing = [];
  for (const name of await readdir(tests)) {
    if (!name.endsWith(".ts")) continue;
    const text = await readFile(join(tests, name), "utf8");
    const launches = /electron\.launch\(|spawn\(executable/.test(text);
    if (launches && !text.includes('EXP_CODE_DESKTOP_HEADLESS: "1"')) missing.push(name);
  }
  assert.deepEqual(missing, []);
});

// Chromium's own keychain (cookies, safeStorage) must never be the computer's: every Electron the
// tests start, including second instances, gets --use-mock-keychain on its command line.
test("every app launch in the specs passes --use-mock-keychain", async () => {
  const missing = [];
  for (const name of await readdir(tests)) {
    if (!name.endsWith(".ts")) continue;
    const text = await readFile(join(tests, name), "utf8");
    const launches = (text.match(/electron\.launch\(|spawn\(executable/g) ?? []).length;
    const flags = (text.match(/--use-mock-keychain/g) ?? []).length;
    if (flags < launches) missing.push(`${name} (${launches} launches, ${flags} flags)`);
  }
  assert.deepEqual(missing, []);
});
