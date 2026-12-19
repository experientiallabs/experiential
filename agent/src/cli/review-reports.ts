/**
 * `exp-code review-reports <file>`: compares base and head diagnostic reports of a change locally.
 * No sign-in, no model, no network: the file is read, compared and summarized on this machine.
 */
import { reviewReportFile, type OfflineReview, type ReviewScope } from "../cyber/offline.js";

export const REVIEW_REPORTS_HELP = `exp-code review-reports <file> [--json]

Compares complete base and head diagnostic reports for a change on this machine.
The file is one JSON document (up to 8 MiB): SARIF 2.1.0 pairs ("format": "sarif-2.1.0")
or normalized reports, with the changed line ranges. Nothing is sent or fetched.

Shows only high-confidence findings on changed lines in the head report;
matching uses all baseline confidence levels. Revisions are as the reports
state, not verified. Zero findings covers only the checks and lines named in
the file; a missing or incomplete report is never treated as clean. Advisory only.

  --json   Print the result as JSON.

Exit 0: no confirmed new findings within the stated scope. 1: new findings.
2: uncertain, incomplete or invalid reports, or a usage error.`;

function scopeLine(scope: ReviewScope): string {
  const lines = [`Scope: ${scope.checks.join(", ")} on ${scope.lines} changed ${scope.lines === 1 ? "line" : "lines"} in ${scope.files} ${scope.files === 1 ? "file" : "files"}.`];
  if (scope.base && scope.head) lines.push(`Revisions: base ${scope.base}, head ${scope.head}, as the reports state (not verified).`);
  lines.push(CONFIDENCE);
  return lines.join("\n");
}

/** Only head candidates must be high confidence; baseline findings of every level take part in matching. */
const CONFIDENCE = "Only high-confidence findings on changed lines in the head report are shown. Matching uses all baseline confidence levels.";

/** Plain text a terminal shows; every value is already sanitized by the review. */
export function reviewText(result: OfflineReview): string {
  switch (result.kind) {
    case "invalid": return `Reports not reviewed. ${result.reason}`;
    case "incomplete": return `Review incomplete. ${result.reason}\nCoverage is missing: nothing was compared.`;
    case "uncertain": return [`No confirmed new findings, but up to ${result.uncertain} may be new: content fingerprints cannot tell a moved finding from a new copy.`, scopeLine(result.scope), "Compare the original reports."].join("\n");
    case "findings": {
      // Mixed results say which part is confirmed, so the uncertain line cannot read as a repeat.
      const confirmed = result.uncertain ? "confirmed new" : "new";
      const lines = [`${result.count} ${confirmed} high-confidence ${result.count === 1 ? "finding" : "findings"} on changed lines:`];
      for (const row of result.shown) {
        const where = row.line === null ? `${row.path} (${row.group ? `group ${row.group}: ` : ""}${row.count} new, exact line ambiguous)` : `${row.path}:${row.line}${row.count > 1 ? ` (${row.count})` : ""}`;
        lines.push(`- ${row.check} / ${row.rule} at ${where}`);
      }
      if (result.hidden) lines.push(`${result.hidden} more in the original reports.`);
      if (result.uncertain) lines.push(`Up to ${result.uncertain} additional ${result.uncertain === 1 ? "finding" : "findings"} may be new: content fingerprints cannot tell a moved finding from a new copy.`);
      return [...lines, scopeLine(result.scope)].join("\n");
    }
    case "none": return [`No confirmed new high-confidence findings within this scope.`, scopeLine(result.scope), "Lines outside the changes and checks not in the file were not compared."].join("\n");
  }
}

export function exitCodeOf(result: OfflineReview): number {
  return result.kind === "none" ? 0 : result.kind === "findings" ? 1 : 2;
}

export async function runReviewReportsCommand(args: readonly string[]): Promise<number> {
  if (args.length === 1 && (args[0] === "--help" || args[0] === "-h")) {
    console.log(REVIEW_REPORTS_HELP);
    return 0;
  }
  const json = args.includes("--json");
  const rest = args.filter((arg) => arg !== "--json");
  if (rest.length !== 1 || rest[0]!.startsWith("-") || args.filter((arg) => arg === "--json").length > 1) {
    console.error("Usage: exp-code review-reports <file> [--json]. See exp-code review-reports --help.");
    return 2;
  }
  const result = await reviewReportFile(rest[0]!);
  console.log(json ? JSON.stringify(result) : reviewText(result));
  return exitCodeOf(result);
}
