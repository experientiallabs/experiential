import { writeFileSync, unlinkSync } from "node:fs";
import { join } from "node:path";

const MOCK_KEYCHAIN = "--use-mock-keychain";

// A headless (test) host marks every Electron it starts with Chromium's mock-keychain switch
// (desktop-headless.ts); it means nothing to the runner.
process.argv = process.argv.filter((arg) => arg !== MOCK_KEYCHAIN);
// Keep the runner tied to its host even if the host is killed without running quit handlers.
if (!process.connected) throw new Error("The desktop runner requires its host IPC channel.");
const runId = process.argv[2];
const sessionOption = process.argv.indexOf("--session-dir");
const sessionDirectory = process.argv[sessionOption + 1];
if (!runId || sessionOption < 0 || !sessionDirectory) throw new Error("Missing desktop runner arguments.");
const owner = join(sessionDirectory, "runs", runId, "desktop-owner.json");
writeFileSync(owner, JSON.stringify({ pid: process.pid }), { mode: 0o600 });
process.once("exit", () => { try { unlinkSync(owner); } catch { /* A killed process can leave its receipt for recovery. */ } });
process.once("disconnect", () => {
  // SIGTERM lets the public runner abort its tools and save the interrupted session.
  const timeout = setTimeout(() => process.kill(-process.pid, "SIGKILL"), 1500);
  timeout.unref();
  process.kill(process.pid, "SIGTERM");
});
// Every desktop run needs the host for first-use approvals, including chats with no connectors.
process.argv.push("--desktop-tools");
process.channel?.ref();
await import(new URL("./runner.mjs", import.meta.url).href);
