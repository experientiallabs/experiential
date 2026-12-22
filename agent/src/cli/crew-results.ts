/**
 * `exp-code crew results TARGET --out DIR`: copy what a bot or channel produced into a folder, for
 * CI artifacts. The transcript lands in DIR/transcript.md and the files of its working folder under
 * DIR/files/, within file and byte limits. The app only reads; this program writes. `run --export
 * DIR` does the same after the run ends.
 */

import { existsSync } from "node:fs";
import { mkdir, rm, writeFile } from "node:fs/promises";
import { dirname, join, resolve, sep } from "node:path";
import { UsageError } from "./crew-args.js";
import { call, type Context, plural, printJson, targetParams } from "./crew-context.js";

/** `500MB`, `2GB`, `64KB`, or plain bytes. */
export function parseCrewSize(text: string): number {
  const match = /^(\d+(?:\.\d+)?)\s*(b|kb|mb|gb)?$/i.exec(text.trim());
  if (!match) throw new UsageError(`"${text}" is not a size. Use a number of bytes or 64KB, 500MB, 2GB.`);
  const unit = { b: 1, kb: 1024, mb: 1024 ** 2, gb: 1024 ** 3 }[(match[2] ?? "b").toLowerCase() as "b"];
  const bytes = Math.floor(Number(match[1]) * unit);
  if (bytes <= 0) throw new UsageError("Sizes must be larger than zero.");
  return bytes;
}

interface ResultsList { target: { name: string }; transcript: string; files: { path: string; size: number }[]; skipped: number; bytes: number }

/** Copies a target's transcript and files into `dir`. Returns what it wrote. */
export async function exportResults(ctx: Context, target: Record<string, unknown>, dir: string): Promise<ResultsList> {
  const force = ctx.parsed.bools.has("--force");
  if (existsSync(dir) && !force) throw new UsageError(`${dir} already exists. Add --force to write into it.`);
  const maxFiles = ctx.parsed.values.get("--max-files");
  const maxBytes = ctx.parsed.values.get("--max-bytes");
  const list = (await call(ctx, "results", {
    ...target,
    ...(maxFiles !== undefined ? { maxFiles: Number.parseInt(maxFiles, 10) } : {}),
    ...(maxBytes !== undefined ? { maxBytes: parseCrewSize(maxBytes) } : {}),
    ...(ctx.parsed.values.has("--root") ? { root: ctx.parsed.values.get("--root") } : {}),
  })) as ResultsList;
  const root = resolve(dir);
  const files = join(root, "files");
  if (force) await rm(files, { recursive: true, force: true });
  await mkdir(files, { recursive: true });
  await writeFile(join(root, "transcript.md"), list.transcript);
  for (const file of list.files) {
    const path = resolve(files, ...file.path.split("/"));
    if (!path.startsWith(files + sep)) throw new UsageError(`The app named a file outside the folder: ${file.path}`);
    await mkdir(dirname(path), { recursive: true });
    const parts: Buffer[] = [];
    let offset = 0;
    for (;;) {
      const chunk = (await call(ctx, "resultFile", { ...target, path: file.path, offset })) as { data: string; done: boolean };
      const bytes = Buffer.from(chunk.data, "base64");
      parts.push(bytes);
      offset += bytes.length;
      if (chunk.done || bytes.length === 0) break;
    }
    await writeFile(path, Buffer.concat(parts));
  }
  return list;
}

export const resultsVerbs = {
  async results(ctx: Context): Promise<number> {
    const out = ctx.parsed.values.get("--out");
    if (out === undefined) throw new UsageError("say where to write the results with --out DIR.");
    const list = await exportResults(ctx, targetParams(ctx, ctx.parsed.args[0]!), resolve(ctx.cwd, out));
    if (ctx.json) printJson(ctx, { files: list.files, skipped: list.skipped, bytes: list.bytes });
    else if (!ctx.quiet) {
      ctx.io.stdout.write(`Wrote the transcript and ${plural(list.files.length, "file")} of ${list.target.name} to ${resolve(ctx.cwd, out)}.\n`);
      if (list.skipped) ctx.io.stderr.write(`exp-code crew: ${plural(list.skipped, "file")} left out by --max-files or --max-bytes.\n`);
    }
    return 0;
  },
};
