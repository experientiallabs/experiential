/**
 * The offline report review: one local file in, one sanitized result out. Nothing is sent, fetched
 * or executed, and no report text (messages, help links, SARIF URIs) reaches the result.
 */
import { constants } from "node:fs";
import { open } from "node:fs/promises";
import { label, reviewPrDetailed, type ShownFinding } from "./pr.js";
import { normalizeReports } from "./sarif.js";
import { parseStrictJson } from "./strict-json.js";

/** The largest report file read (the same bound as the CI producer's envelope). */
export const MAX_REPORT_BYTES = 8 * 1024 * 1024;

/** What a review covered: the checks compared, the changed files and lines, and the confidence compared. */
export interface ReviewScope {
  /** Sanitized check names, in the order the file lists them. */
  checks: string[];
  files: number;
  lines: number;
  /** Only high-confidence findings on changed lines in the head report count as new; matching uses all baseline confidence levels. */
  confidence: "high";
  /** The first 12 characters of the compared revisions, when the file names them. */
  base: string | null;
  head: string | null;
}

/**
 * Every outcome is a distinct kind, so no host can mistake missing coverage for a clean result:
 * - `invalid`: the file could not be read, parsed (duplicate keys included) or converted.
 * - `incomplete`: the reports parsed but do not cover the comparison (a missing report, an
 *   incomplete run, invalid paths); nothing was compared.
 * - `uncertain`: no confirmed new finding, but some may be new (content fingerprints cannot tell
 *   a move from a new copy).
 * - `findings`: confirmed new high-confidence findings on changed lines (and maybe more uncertain).
 * - `none`: zero confirmed new findings within `scope`, which is never a statement about anything else.
 */
export type OfflineReview =
  | { kind: "invalid"; reason: string }
  | { kind: "incomplete"; reason: string }
  | { kind: "uncertain"; uncertain: number; scope: ReviewScope }
  | { kind: "findings"; count: number; uncertain: number; shown: ShownFinding[]; hidden: number; scope: ReviewScope }
  | { kind: "none"; scope: ReviewScope };

/** A message written here, safe to show; system errors can quote private paths or file contents. */
class ReportFileError extends Error {}

/** Reads one regular file without following a link, up to the bound, and refuses a file that changed while read. */
export async function readReportFile(path: string, limit = MAX_REPORT_BYTES): Promise<string> {
  let file;
  try { file = await open(path, constants.O_RDONLY | constants.O_NONBLOCK | constants.O_NOFOLLOW); }
  catch { throw new ReportFileError("Could not open the file. Choose a readable regular file (not a link)."); }
  try {
    const stat = await file.stat();
    if (!stat.isFile() || stat.size > limit) throw new ReportFileError(`Choose a regular JSON file up to ${Math.floor(limit / 1024 / 1024)} MiB.`);
    const bytes = Buffer.alloc(Math.min(stat.size + 1, limit + 1));
    let size = 0;
    while (size < bytes.length) {
      const { bytesRead } = await file.read(bytes, size, bytes.length - size);
      if (bytesRead === 0) break;
      size += bytesRead;
    }
    const after = await file.stat();
    if (size !== stat.size || after.size !== size || after.ctimeMs !== stat.ctimeMs) throw new ReportFileError("The file changed while it was read. Save a stable copy and try again.");
    try { return new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(0, size)); }
    catch { throw new ReportFileError("The file is not UTF-8 text."); }
  } catch (error) {
    if (error instanceof ReportFileError) throw error;
    throw new ReportFileError("Could not read the file.");
  } finally { await file.close(); }
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * What was compared. Only read once reviewPr accepted the input, so the shape is known valid. Null
 * when the changed lines add up past what a number counts exactly: a scope is never rounded.
 */
function scopeOf(input: Record<string, unknown>): ReviewScope | null {
  const changes = input.changes as { path: string; start: number; end: number }[];
  const checks = input.checks as { name: string }[];
  const byFile = new Map<string, { start: number; end: number }[]>();
  for (const { path, start, end } of changes) {
    const ranges = byFile.get(path);
    // Appended in place: a report may list 50,000 ranges for one file.
    if (ranges) ranges.push({ start, end });
    else byFile.set(path, [{ start, end }]);
  }
  let lines = 0;
  for (const ranges of byFile.values()) {
    ranges.sort((a, b) => a.start - b.start);
    let covered = 0;
    for (const { start, end } of ranges) {
      if (end <= covered) continue;
      lines += end - Math.max(start, covered + 1) + 1;
      if (!Number.isSafeInteger(lines)) return null;
      covered = end;
    }
  }
  const short = (sha: unknown) => typeof sha === "string" ? sha.slice(0, 12) : null;
  return { checks: checks.map(({ name }) => label(name, 32)), files: byFile.size, lines, confidence: "high", base: short(input.baseSha), head: short(input.headSha) };
}

const TOO_LARGE = "The changed line ranges add up to more lines than can be counted exactly. Split the comparison into smaller reports.";

/** The reason in a reviewPr summary, without its fixed prefix or Markdown code marks (labels are already sanitized). */
function reasonOf(summary: string): string {
  return summary.replace(/^Review incomplete\. /, "").replaceAll("`", "");
}

/** Reviews already decoded text: strict JSON (duplicate keys refused), then normalization, then the comparison. */
export function reviewReportText(text: string): OfflineReview {
  let raw: unknown;
  try { raw = parseStrictJson(text); }
  catch { return { kind: "invalid", reason: "The file is not valid JSON, or it repeats a field name." }; }
  const input = normalizeReports(raw);
  if (input === null) {
    return { kind: "invalid", reason: "The SARIF reports could not be compared: each check needs one completed, successful run per side, with matching tool versions, revisions and repository, and rules that state a precision." };
  }
  const { report, shown, hidden } = reviewPrDetailed(input);
  if (report.status === "incomplete" && !report.uncertain) return { kind: "incomplete", reason: reasonOf(report.summary) };
  if (!record(input)) return { kind: "incomplete", reason: "Nothing was compared." };
  const scope = scopeOf(input);
  if (!scope) return { kind: "invalid", reason: TOO_LARGE };
  switch (report.status) {
    case "incomplete": return { kind: "uncertain", uncertain: report.uncertain ?? 0, scope };
    case "review": return { kind: "findings", count: report.count ?? 0, uncertain: report.uncertain ?? 0, shown, hidden, scope };
    case "clear": return { kind: "none", scope };
  }
}

/** Reads and reviews one local report file. Never throws: an unreadable file is an `invalid` result. */
export async function reviewReportFile(path: string): Promise<OfflineReview> {
  let text: string;
  try { text = await readReportFile(path); }
  catch (error) { return { kind: "invalid", reason: error instanceof ReportFileError ? error.message : "Could not read the file." }; }
  return reviewReportText(text);
}
