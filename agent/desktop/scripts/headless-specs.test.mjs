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
