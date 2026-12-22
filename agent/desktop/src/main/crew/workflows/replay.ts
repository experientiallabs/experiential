/**
 * GP-21: the host side of exact replay. A saved file step is written and a saved shell step is run
 * in the chat's own folder, exactly as saved, with the run's inputs as environment variables. A path
 * or folder outside the chat's folder is refused (the bot can still do such a step itself).
 */
import { execFile } from "node:child_process";
import { mkdir, realpath, writeFile } from "node:fs/promises";
import { dirname, isAbsolute, relative, resolve } from "node:path";
import type { ReplayResult, ReplayStep } from "./runner.js";

const OUTPUT_CHARS = 4_000;

/** The path inside `root`, or an error naming why not. */
export async function inside(root: string, path: string): Promise<string> {
  const base = await realpath(root);
  const target = resolve(base, path);
  const rel = relative(base, target);
  if (rel.startsWith("..") || isAbsolute(rel)) throw new Error(`${path} is outside the chat's folder, so it is not replayed.`);
  return target;
}

export async function replayStep(step: ReplayStep, root: string): Promise<ReplayResult> {
  const started = Date.now();
  const seconds = () => Math.round((Date.now() - started) / 100) / 10;
  if (step.kind === "file") {
    const target = await inside(root, step.path);
    await mkdir(dirname(target), { recursive: true });
    await writeFile(target, step.content);
    return { ok: true, output: `Wrote ${step.path} (${Buffer.byteLength(step.content)} bytes).`, seconds: seconds() };
  }
  const cwd = step.cwd ? await inside(root, step.cwd) : await realpath(root);
  return new Promise((done) => {
    execFile("/bin/bash", ["-c", step.command], { cwd, timeout: step.timeoutSeconds * 1000, maxBuffer: 1_000_000,
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: process.env.HOME ?? cwd, LANG: process.env.LANG ?? "C.UTF-8", ...step.env } },
    (error, stdout, stderr) => {
      const output = `${String(stdout)}${stderr ? `\n${String(stderr)}` : ""}`.trim().slice(-OUTPUT_CHARS);
      if (!error) { done({ ok: true, output, seconds: seconds() }); return; }
      const why = (error as NodeJS.ErrnoException & { killed?: boolean }).killed ? `Took longer than ${step.timeoutSeconds} s` : `Exited with ${typeof error.code === "number" ? error.code : "an error"}${output ? `: ${output.split("\n").at(-1)}` : ""}`;
      done({ ok: false, error: why, ...(output ? { output } : {}), seconds: seconds() });
    });
  });
}
