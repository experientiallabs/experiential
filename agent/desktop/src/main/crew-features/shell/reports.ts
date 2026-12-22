import { mkdir, readdir, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { scrub } from "./diagnostics.js";

/** A bug report kept on this computer (`<shell data>/reports`), listed in Settings > Diagnostics. */
export interface BugReport { name: string; at: number; bytes: number }

export const REPORTS = "reports";
const NAME = /^bug-[0-9TZ-]+\.json$/;
export const MAX_SUMMARY = 1_000;

/**
 * Writes a bug report: the diagnostics bundle (which never holds message text, keys or secret
 * values) and the reporter's summary, scrubbed of key-shaped text, the home folder and every saved
 * secret's value. Nothing is sent anywhere; the person decides what to do with the file.
 */
export async function writeBugReport(dataDir: string, input: { summary: string; bot: string | null; diagnostics: Record<string, unknown>; hide(text: string): Promise<string> }, at = Date.now()): Promise<BugReport> {
  const folder = join(dataDir, REPORTS);
  await mkdir(folder, { recursive: true, mode: 0o700 });
  const name = `bug-${new Date(at).toISOString().replace(/[:.]/g, "-")}.json`;
  const summary = scrub(await input.hide(input.summary.slice(0, MAX_SUMMARY)));
  const body = `${JSON.stringify({ report: { summary, by: input.bot, at: new Date(at).toISOString() }, diagnostics: input.diagnostics }, null, 2)}\n`;
  await writeFile(join(folder, name), body, { mode: 0o600 });
  return { name, at, bytes: Buffer.byteLength(body) };
}

/** The reports in the folder, newest first. */
export async function listBugReports(dataDir: string): Promise<BugReport[]> {
  const folder = join(dataDir, REPORTS);
  const names = (await readdir(folder).catch(() => [] as string[])).filter((name) => NAME.test(name));
  const reports = await Promise.all(names.map(async (name) => {
    const info = await stat(join(folder, name)).catch(() => null);
    return info ? { name, at: info.mtimeMs, bytes: info.size } : null;
  }));
  return reports.filter((report): report is BugReport => !!report).sort((a, b) => b.at - a.at);
}

/** A report's path, for a name the window sends back: only a report file in the folder. */
export function reportPath(dataDir: string, name: unknown): string {
  if (typeof name !== "string" || !NAME.test(name)) throw new Error("Choose a bug report.");
  return join(dataDir, REPORTS, name);
}
