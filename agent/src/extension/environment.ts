/**
 * Which everyday commands this computer lacks, told to the model up front.
 *
 * Models reach for `rg` and `python3` first; on a machine without them the first command fails
 * and the model guesses its way to an alternative (or a document skill tries `pip install` with
 * no Python at all). One line in the system prompt names what is missing and what to use instead.
 * Only for local sessions: a sandbox's commands run as another account with its own PATH.
 */

import { accessSync, constants } from "node:fs";
import { delimiter, join } from "node:path";

/** Commands worth naming when absent, with what to do instead. */
const WATCHED: ReadonlyArray<{ names: string[]; advice: string }> = [
  { names: ["rg"], advice: "rg (search with grep -rn instead)" },
  { names: ["python3", "python"], advice: "python3 (the document and data skills need it: ask the user to install Python 3 before using them, and do other work with node or bash)" }
];

/** Whether `name` is an executable on `path` (honoring PATHEXT on Windows). */
export function onPath(name: string, env: NodeJS.ProcessEnv = process.env, platform: NodeJS.Platform = process.platform): boolean {
  const extensions = platform === "win32" ? (env.PATHEXT ?? ".EXE;.CMD;.BAT").split(";").filter(Boolean) : [""];
  for (const dir of (env.PATH ?? env.Path ?? "").split(platform === "win32" ? ";" : delimiter)) {
    if (dir === "") continue;
    for (const extension of extensions) {
      try {
        accessSync(join(dir, `${name}${extension}`), platform === "win32" ? constants.F_OK : constants.X_OK);
        return true;
      } catch {
        // Not here.
      }
    }
  }
  return false;
}

/** The prompt line naming missing commands, or undefined when nothing watched is missing. */
export function missingCommandsNote(has: (name: string) => boolean = (name) => onPath(name)): string | undefined {
  const missing = WATCHED.filter((entry) => !entry.names.some(has)).map((entry) => entry.advice);
  return missing.length === 0 ? undefined : `- Not installed on this computer: ${missing.join("; ")}.`;
}
