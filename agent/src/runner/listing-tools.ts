/**
 * The read-only listing tools a local run gets beside read: `ls` (500 entries at most), `find` and,
 * when ripgrep is on this computer, `grep`. They only read, so recovery replays them and the
 * desktop host lets a call inside the chat's folder run without asking.
 *
 * Nothing is downloaded: Pi's own `find` fetches `fd` on first use, so `find` here walks the folder
 * with Node's glob instead, and `grep` (which always needs ripgrep) is offered only where `rg` is
 * already on the PATH.
 */

import { accessSync, constants, statSync } from "node:fs";
import { glob } from "node:fs/promises";
import { delimiter, join } from "node:path";
import { createFindToolDefinition, createGrepToolDefinition, createLsToolDefinition, type FindOperations, type ToolDefinition } from "@earendil-works/pi-coding-agent";

/** Folders a search never walks into (Pi asks for these same two). */
const SKIPPED = new Set(["node_modules", ".git"]);

/** Whether an executable named `name` is on the PATH, found without running anything. */
export function onPath(name: string, path = process.env.PATH ?? ""): boolean {
  return path.split(delimiter).some((dir) => {
    if (!dir) return false;
    try { accessSync(join(dir, name), constants.X_OK); return statSync(join(dir, name)).isFile(); } catch { return false; }
  });
}

/** `find` on Node's glob: a pattern without a slash matches a file name at any depth, as `fd --glob` does. */
export const nodeFindOperations: FindOperations = {
  exists: (path) => { try { statSync(path); return true; } catch { return false; } },
  glob: async (pattern, cwd, options) => {
    const found: string[] = [];
    const skip = (path: string) => path.split(/[\\/]/).some((part) => SKIPPED.has(part));
    for await (const path of glob(pattern.includes("/") ? pattern : `**/${pattern}`, { cwd, exclude: skip })) {
      if (found.length >= options.limit) break;
      found.push(join(cwd, path));
    }
    return found;
  },
};

/** The listing tools for a run in `cwd`. */
export function listingTools(cwd: string, rgOnPath = onPath("rg")): ToolDefinition[] {
  return [
    createLsToolDefinition(cwd) as ToolDefinition,
    createFindToolDefinition(cwd, { operations: nodeFindOperations }) as ToolDefinition,
    ...(rgOnPath ? [createGrepToolDefinition(cwd) as ToolDefinition] : []),
  ];
}
