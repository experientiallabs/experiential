#!/usr/bin/env node
// A stand-in for the macOS key helper in tests (EXP_CODE_DESKTOP_NATIVE_HELPER, headless runs only):
// it answers every request "ok" and reports the modifier keys written to EXP_FAKE_HELPER_FLAGS
// ("control,shift", or empty for none) as the helper's "flags" messages.
import { existsSync, readFileSync } from "node:fs";
import { createInterface } from "node:readline";

const file = process.env.EXP_FAKE_HELPER_FLAGS;
const say = (message) => process.stdout.write(`${JSON.stringify(message)}\n`);
say({ type: "ready" });
createInterface({ input: process.stdin }).on("line", (line) => {
  try {
    const message = JSON.parse(line);
    if (typeof message.id === "number") say({ id: message.id, ok: true });
  } catch { /* Not a request. */ }
});
let last = "";
setInterval(() => {
  const now = file && existsSync(file) ? readFileSync(file, "utf8").trim() : "";
  if (now === last) return;
  last = now;
  say({ type: "flags", flags: now ? now.split(",") : [] });
}, 50);
process.stdin.on("end", () => process.exit(0));
