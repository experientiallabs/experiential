/**
 * The local `write` tool, refusing to write through a link whose target does not exist: the system
 * answer would be a bare ENOENT, or a new file somewhere the link points. The refusal names the
 * link and its target; `replace_link: true` removes that dangling link and writes a plain file in
 * its place. A link to a file that exists is written through, as before.
 */

import { lstat, readlink, stat, unlink } from "node:fs/promises";
import { createWriteToolDefinition, type ToolDefinition } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { homedir } from "node:os";
import { isAbsolute, resolve } from "node:path";

/** The target of `path` when it is a link that leads nowhere; null otherwise. */
export async function danglingTarget(path: string): Promise<string | null> {
  try {
    if (!(await lstat(path)).isSymbolicLink()) return null;
  } catch { return null; }
  try { await stat(path); return null; } catch { return await readlink(path).catch(() => "?"); }
}

const expand = (path: string, cwd: string) => {
  const bare = path.startsWith("@") ? path.slice(1) : path;
  const home = bare === "~" ? homedir() : bare.startsWith("~/") ? resolve(homedir(), bare.slice(2)) : bare;
  return isAbsolute(home) ? home : resolve(cwd, home);
};

export function linkSafeWriteTool(cwd: string): ToolDefinition {
  const base = createWriteToolDefinition(cwd) as ToolDefinition;
  const parameters = Type.Object({
    path: Type.String({ description: "Path to the file to write (relative or absolute)" }),
    content: Type.String({ description: "Content to write to the file" }),
    replace_link: Type.Optional(Type.Boolean({ description: "Only after a refusal that names a broken link: remove that link and write a plain file in its place." })),
  });
  return {
    ...base,
    parameters,
    async execute(id, params, signal, onUpdate, ctx) {
      const { path, content, replace_link: replace } = params as { path: string; content: string; replace_link?: boolean };
      const absolute = expand(path, ctx?.cwd || cwd);
      const target = await danglingTarget(absolute);
      if (target !== null) {
        if (replace !== true) throw new Error(`${path} is a link to ${target}, which does not exist, so nothing was written. To replace the link with a plain file, call write again with replace_link set to true.`);
        await unlink(absolute);
      }
      return base.execute(id, { path, content }, signal, onUpdate, ctx);
    },
  } as ToolDefinition;
}
