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
// Receive the credential on the inherited parent IPC channel after exec. The runner's
// original OS environment and command line contain no key. The shared runner consumes
// this process-local value before starting any tools.
process.env.AGENT_GATEWAY_KEY = await new Promise<string>((resolve, reject) => {
  const timer = setTimeout(() => reject(new Error("The desktop host did not supply a gateway credential.")), 15_000);
  process.once("message", (message: unknown) => {
    clearTimeout(timer);
    const grant = message as { type?: unknown; key?: unknown } | null;
    if (grant?.type !== "gateway" || typeof grant.key !== "string" || !grant.key) reject(new Error("Invalid desktop gateway credential."));
    else resolve(grant.key);
  });
});
process.channel?.unref();
await import(new URL("./runner.mjs", import.meta.url).href);
