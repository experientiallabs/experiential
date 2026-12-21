// Starts the built app as Crew with its own data folder, so a run from source never shares
// conversations, settings, sign-in or the single-instance lock with an installed Exp Desktop.
// Extra arguments go to Electron (`npm run start:crew -- --some-switch`).
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import electron from "electron";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
if (!existsSync(join(root, "dist", "main.cjs"))) {
  console.error("Exp Desktop is not built yet. Run `npm run dev:crew` (or `npm run build`) first.");
  process.exit(1);
}
const appData = process.platform === "darwin" ? join(homedir(), "Library", "Application Support")
  : process.env.XDG_CONFIG_HOME || join(homedir(), ".config");
const data = process.env.EXP_CODE_DESKTOP_DATA || join(appData, "Exp Desktop Crew Preview");
console.log(`Starting Exp Desktop Crew. Data folder: ${data}`);
const child = spawn(electron, [root, ...process.argv.slice(2)], {
  stdio: "inherit",
  env: { ...process.env, EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_DATA: data },
});
child.on("exit", (code, signal) => process.exit(signal ? 1 : code ?? 0));
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => child.kill(signal));
