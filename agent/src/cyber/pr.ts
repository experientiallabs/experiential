import { createHash } from "node:crypto";

export type Report = {
  status: "clear" | "review" | "incomplete";
  summary: string;
  count: number | null;
  /** Upper bound on additional findings when content alone cannot establish continuity. */
  uncertain?: number;
};

type FingerprintKind = "content" | "occurrence";
type Range = { start: number; end: number };
type Rename = { base: string; head: string };
type Renames = { byBase: ReadonlyMap<string, string>; heads: ReadonlySet<string> };
type Match = { check: string; rule: string; path: string; line: number | null; count: number };
type Occurrences = {
  path: string;
  rule: string;
  base: Set<number>;
  head: Map<number, boolean>;
};

const displayLimit = 5;
const maxRows = 50_000;

function fields(value: unknown, ...names: string[]): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    && Object.keys(value).length === names.length && names.every(name => Object.hasOwn(value, name));
}

function text(value: unknown, max = 256): value is string {
  return typeof value === "string" && value.length <= max && value.trim().length > 0 && !/\p{Cc}/u.test(value);
}

function repoPath(value: unknown): value is string {
  return text(value, 4096) && !/^(?:[a-z][a-z0-9+.\-]*:)|\\/i.test(value)
    && value.split("/").every(part => part !== "" && part !== "." && part !== "..");
}

function revision(value: unknown): boolean {
  return typeof value === "string" && /^[0-9a-f]{40}$/.test(value);
}

function rename(value: unknown): value is Rename {
  return fields(value, "base", "head") && repoPath(value.base) && repoPath(value.head) && value.base !== value.head;
}

/** The producer verifies moves. Never infer them from similar paths or matching fingerprints. */
function verifiedRenames(rows: unknown, changes: ReadonlyMap<string, Range[]>): Renames | undefined {
  if (!Array.isArray(rows) || rows.length > maxRows) return;
  const byBase = new Map<string, string>();
  const heads = new Set<string>();
  for (const row of rows) {
    if (!rename(row)) return;
    const { base, head } = row;
    // Reused paths (including swaps and chains) make implicit same-path matches ambiguous.
    if (changes.has(base) || byBase.has(base) || byBase.has(head) || heads.has(base) || heads.has(head)) return;
    byBase.set(base, head);
    heads.add(head);
  }
  return { byBase, heads };
}

function lineNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0;
}

/** Index inclusive head ranges without expanding them or scanning the diff per result. */
function changedLines(changes: unknown): Map<string, Range[]> | undefined {
  if (!Array.isArray(changes) || changes.length > maxRows) return;
  const files = new Map<string, Range[]>();
  for (const change of changes) {
    if (!fields(change, "path", "start", "end")) return;
    const { path, start, end } = change;
    if (!repoPath(path) || !lineNumber(start) || !lineNumber(end) || end < start) return;
    const ranges = files.get(path) ?? [];
    ranges.push({ start, end });
    files.set(path, ranges);
  }
  for (const ranges of files.values()) {
    ranges.sort((a, b) => a.start - b.start);
    // Prefix maxima make the last range starting before a line sufficient, even with overlaps.
    let end = 0;
    for (const range of ranges) range.end = end = Math.max(end, range.end);
  }
  return files;
}

function contains(ranges: Range[], line: number): boolean {
  let lo = 0, hi = ranges.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (ranges[mid]!.start <= line) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 && ranges[lo - 1]!.end >= line;
}

function ingest(
  report: unknown, side: "base" | "head", groups: Map<string, Occurrences>, renames: Renames, kind: FingerprintKind,
): "ok" | "invalid" | "conflict" {
  if (!fields(report, "complete", "findings") || report.complete !== true
    || !Array.isArray(report.findings) || report.findings.length > maxRows) return "invalid";
  for (const finding of report.findings) {
    if (!fields(finding, "rule", "path", "fingerprint", "line", "confidence")) return "invalid";
    const { rule, path: reported, fingerprint, line, confidence } = finding;
    if (!text(rule) || !repoPath(reported) || !text(fingerprint, 1024) || !lineNumber(line)
      || (confidence !== "high" && confidence !== "medium" && confidence !== "low")) return "invalid";
    if (side === "base" ? renames.heads.has(reported) : renames.byBase.has(reported)) return "invalid";
    const path = side === "base" ? renames.byBase.get(reported) ?? reported : reported;
    // Attested IDs are unique across the entire check, not just within a file.
    const key = kind === "occurrence" ? fingerprint : JSON.stringify([rule, path, fingerprint]);
    let group = groups.get(key);
    if (!group) {
      group = { rule, path, base: new Set(), head: new Map() };
      groups.set(key, group);
    }
    if (kind === "occurrence" && (group.rule !== rule || group.path !== path
      || (group[side].size > 0 && !group[side].has(line)))) return "conflict";
    if (side === "base") group.base.add(line);
    else group.head.set(line, confidence === "high" || group.head.get(line) === true);
  }
  return "ok";
}

/** Record the minimum confirmed increase and return the upper bound on additional copies. */
function recordMatches(
  matches: Match[], check: string, group: Occurrences, ranges: Range[], kind: FingerprintKind,
): number {
  const { rule, path, base, head } = group;
  if (kind === "occurrence" && base.size) return 0;
  let candidates = 0;
  for (const [line, high] of head) {
    if (!high || !contains(ranges, line)) continue;
    candidates++;
    if (!base.size) matches.push({ check, rule, path, line, count: 1 });
  }
  // Any base occurrence could have moved to any candidate, or been replaced.
  // Neither exact positions nor other copies can resolve content-only matches.
  const uncertain = Math.min(candidates, base.size);
  if (uncertain && candidates > uncertain) matches.push({ check, rule, path, line: null, count: candidates - uncertain });
  return uncertain;
}

// Never interpolate arbitrary report text into Markdown, terminal output or runner commands.
export function label(value: string, limit: number): string {
  const safe = value.replace(/[^a-zA-Z0-9_./ -]/g, "?").trim().replace(/ +/g, " ");
  if (safe === value && safe.length <= limit) return safe;
  // Markdown folds whitespace. Sanitized labels and common path suffixes can
  // also coincide, so mark any lossy display with a digest of the label alone.
  const tag = `~${createHash("sha256").update(value, "utf16le").digest("hex").slice(0, 10)}`;
  if (safe.length + tag.length <= limit) return safe + tag;
  const prefix = `${safe.slice(0, 8)}${tag}...`;
  return prefix + safe.slice(prefix.length - limit);
}

function compare(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function sameLocation(a: Match, b: Match | undefined): boolean {
  return b !== undefined && a.path === b.path && a.line === b.line && a.check === b.check && a.rule === b.rule;
}

/** One displayed row of a review: sanitized labels only, never fingerprints or report text. */
export type ShownFinding = { check: string; rule: string; path: string; line: number | null; group: number | null; count: number };
/** The report and the rows its summary lists, for a host that renders them itself. */
export type DetailedReport = { report: Report; shown: ShownFinding[]; hidden: number };

function summarize(matches: Match[], uncertain: number): DetailedReport {
  const count = matches.reduce((total, match) => total + match.count, 0);
  const noun = uncertain === 1 ? "finding" : "findings";
  const explanation = "Content fingerprints cannot establish which occurrences moved.";
  if (!count && uncertain) {
    return { shown: [], hidden: 0, report: {
      status: "incomplete", count: null, uncertain,
      summary: `Review incomplete. Up to ${uncertain} high-confidence ${noun} on checked lines may be new. ${explanation} Compare the original reports.`,
    } };
  }
  if (!count) return { shown: [], hidden: 0, report: { status: "clear", count, summary: "No confirmed new high-confidence findings on checked lines." } };
  matches.sort((a, b) => Number(a.line === null) - Number(b.line === null)
    || compare(a.path, b.path) || (a.line ?? 0) - (b.line ?? 0)
    || compare(a.check, b.check) || compare(a.rule, b.rule) || a.count - b.count);
  const qualifier = uncertain ? "At least " : "";
  const lines = [`${qualifier}${count} new high-confidence finding${count === 1 ? "" : "s"} on checked lines:`];
  const rows: ShownFinding[] = [];
  let hidden = count, groupNumber = 0;
  for (let i = 0, shown = 0; i < matches.length && shown < displayLimit; shown++) {
    const match = matches[i]!;
    const { check, rule, path, line } = match;
    // A missing line is not a shared location. Distinguish ambiguous groups by
    // display order, never by fingerprint. Only combine known matching lines.
    groupNumber = sameLocation(match, matches[i - 1]) ? groupNumber + 1 : 1;
    const numbered = groupNumber > 1 || sameLocation(match, matches[i + 1]);
    const ordinal = numbered ? `group ${groupNumber}: ` : "";
    let occurrences = match.count;
    i++;
    while (line !== null && sameLocation(match, matches[i])) occurrences += matches[i++]!.count;
    const file = label(path, 96);
    const where = line === null
      ? `in \`${file}\` (${ordinal}${occurrences} new, exact line${occurrences === 1 ? "" : "s"} ambiguous)`
      : `at \`${file}:${line}\`${occurrences > 1 ? ` (${occurrences} findings)` : ""}`;
    lines.push(`- \`${label(check, 32)} / ${label(rule, 48)}\` ${where}`);
    // Exact lines are coalesced above, so only an ambiguous row carries its group number, as in the summary.
    rows.push({ check: label(check, 32), rule: label(rule, 48), path: file, line, group: line === null && ordinal ? groupNumber : null, count: occurrences });
    hidden -= occurrences;
  }
  if (hidden) lines.push("", `${hidden} more in the original reports.`);
  if (uncertain) lines.push("", `Up to ${uncertain} additional ${noun} may be new. ${explanation}`);
  lines.push("", "Review the original reports before merging.");
  return { shown: rows, hidden, report: { status: "review", count, ...(uncertain ? { uncertain } : {}), summary: lines.join("\n") } };
}

function incomplete(reason: string): DetailedReport {
  return { shown: [], hidden: 0, report: { status: "incomplete", count: null, summary: `Review incomplete. ${reason}` } };
}

/** Compare complete, normalized reports supplied by a trusted CI producer. No source is read. */
export function reviewPr(input: unknown): Report {
  return reviewPrDetailed(input).report;
}

/** `reviewPr` with the rows its summary lists, already sanitized for display. */
export function reviewPrDetailed(input: unknown): DetailedReport {
  const optional = ["baseSha", "headSha", "renames"].filter(key => input != null && Object.hasOwn(input, key));
  if (!fields(input, "complete", "changes", "checks", ...optional) || input.complete !== true
    || !Array.isArray(input.checks) || !input.checks.length || input.checks.length > 64) {
    return incomplete("Supply a complete diff and the full set of expected checks.");
  }
  if ((Object.hasOwn(input, "baseSha") || Object.hasOwn(input, "headSha"))
    && (!revision(input.baseSha) || !revision(input.headSha))) {
    return incomplete("Supply both baseSha and headSha as full lowercase commit IDs.");
  }
  const files = changedLines(input.changes);
  if (!files) return incomplete("Supply repository-relative paths and valid added line ranges.");
  const renames = verifiedRenames(Object.hasOwn(input, "renames") ? input.renames : [], files);
  if (!renames) return incomplete("Supply verified, disjoint base-to-head file renames and use head paths for changes.");
  const names = new Set<string>();
  const matches: Match[] = [];
  let uncertain = 0;
  for (const check of input.checks) {
    const attested = check != null && Object.hasOwn(check, "fingerprintKind");
    const keys = attested ? ["name", "fingerprintKind"] : ["name"];
    if (!fields(check, ...keys, "base", "head")) {
      if ((fields(check, ...keys, "base") || fields(check, ...keys, "head")) && text(check.name)) {
        const missing = Object.hasOwn(check, "base") ? "head" : "base";
        return incomplete(`Supply the missing ${missing} report for \`${label(check.name, 32)}\`.`);
      }
      return incomplete("Supply one base and head report per distinct check name.");
    }
    if (!text(check.name)) return incomplete("Supply a valid name for each check.");
    if (names.has(check.name)) return incomplete(`Supply only one report pair for \`${label(check.name, 32)}\`.`);
    names.add(check.name);
    const kind = attested ? check.fingerprintKind : "content";
    if (kind !== "content" && kind !== "occurrence") {
      return incomplete(`Set fingerprintKind to content or occurrence for \`${label(check.name, 32)}\`.`);
    }
    const groups = new Map<string, Occurrences>();
    for (const side of ["base", "head"] as const) {
      const status = ingest(check[side], side, groups, renames, kind);
      if (status === "conflict") {
        return incomplete(`Conflicting occurrence IDs in \`${label(check.name, 32)}\`. Check unique locations, rules and verified renames.`);
      }
      if (status === "invalid") {
        return incomplete(`Provide a complete, valid ${side} report for \`${label(check.name, 32)}\` using ${side} paths.`);
      }
    }
    for (const group of groups.values()) {
      const ranges = files.get(group.path);
      if (ranges) uncertain += recordMatches(matches, check.name, group, ranges, kind);
    }
  }
  return summarize(matches, uncertain);
}
