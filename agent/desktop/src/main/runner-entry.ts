import { writeFileSync, unlinkSync } from "node:fs";
import { join } from "node:path";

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
// With connectors, the child waits on the parent's IPC pipe during startup and write reviews.
if (process.argv.includes("--desktop-connectors")) process.channel?.ref();
else process.channel?.unref();
await import(new URL("./runner.mjs", import.meta.url).href);
