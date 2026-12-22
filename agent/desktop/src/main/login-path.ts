import { execFile } from "node:child_process";
import { delimiter } from "node:path";

const MARK = "__EXP_LOGIN_PATH__";

/**
 * The PATH a person's login shell sets up (Homebrew, nvm, pyenv...). An app opened from the Dock or a
 * launcher starts with a short system PATH, so the bots' commands would miss tools the person's terminal
 * has. Asks `$SHELL -ilc` once, bounded by `timeoutMs`; null when there is no shell or it does not answer.
 */
export function readLoginPath(shell: string | undefined, timeoutMs = 3000, run: typeof execFile = execFile): Promise<string | null> {
  if (!shell || !shell.startsWith("/")) return Promise.resolve(null);
  return new Promise((resolve) => {
    run(shell, ["-ilc", `printf '${MARK}%s${MARK}' "$PATH"`], { timeout: timeoutMs, encoding: "utf8", env: { ...process.env, DISABLE_AUTO_UPDATE: "true" } }, (error, stdout) => {
      const match = new RegExp(`${MARK}(.*?)${MARK}`, "s").exec(String(stdout ?? ""));
      resolve(error && !match ? null : match?.[1]?.trim() || null);
    });
  });
}

/** The login shell's entries first, then the app's own entries it did not list, each once. */
export function mergePath(login: string | null, current: string | undefined): string {
  const entries = [...(login ?? "").split(delimiter), ...(current ?? "").split(delimiter)].filter((entry) => entry.startsWith("/"));
  return [...new Set(entries)].join(delimiter);
}
