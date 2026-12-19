import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import type { ReportReviewResult, ReviewScope } from "../../../../main/crew-features/report-review-types.js";
import { ReportReviewBody } from "./ReportReviewBody.js";

type Reviewed = Exclude<ReportReviewResult, { kind: "cancelled" }>;
const scope: ReviewScope = { checks: ["policy"], files: 2, lines: 3, confidence: "high", base: "aaaaaaaaaaaa", head: "bbbbbbbbbbbb" };
const render = (result: Reviewed) => renderToStaticMarkup(<ReportReviewBody result={result} />);
const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
// Words a verdict badge would use; none of them may describe a review result.
const VERDICT = /\b(safe|clean|secure|passed|no (issues|vulnerabilities|problems))\b/i;

it("never claims safety on zero findings: it names the scope and what was not checked", () => {
  const shown = text(render({ kind: "none", scope, file: "reports.json" }));
  expect(shown).toContain("No confirmed new findings in this scope");
  expect(shown).toContain("Checks: policy");
  expect(shown).toContain("3 changed lines in 2 files");
  expect(shown).toContain("Base aaaaaaaaaaaa, head bbbbbbbbbbbb, as the reports state (not verified)");
  expect(shown).toContain("Only high-confidence findings on changed lines in the head report are shown. Matching uses all baseline confidence levels.");
  expect(shown).not.toMatch(/lower-confidence findings were not|Medium- and low-confidence/);
  expect(shown).toContain("Not checked");
  expect(shown).toContain("Lines outside the changes");
  expect(shown).not.toMatch(VERDICT);
});

it("says coverage is missing for invalid and incomplete reports, with the reason", () => {
  for (const kind of ["invalid", "incomplete"] as const) {
    const html = render({ kind, reason: "Supply the missing head report for `policy`.", file: "reports.json" });
    const shown = text(html);
    expect(shown).toContain(kind === "invalid" ? "Not reviewed" : "Review incomplete");
    expect(shown).toContain("Supply the missing head report for `policy`.");
    expect(html).toContain('data-coverage="missing"');
    expect(shown).toContain("Coverage is missing, so nothing was compared.");
    expect(shown).not.toMatch(VERDICT);
    expect(shown).not.toContain("No confirmed new findings");
  }
});

it("shows uncertain matches as possibly new, never as zero", () => {
  const shown = text(render({ kind: "uncertain", uncertain: 2, scope, file: "reports.json" }));
  expect(shown).toContain("Up to 2 findings may be new");
  expect(shown).toContain("cannot tell a moved finding from a new copy");
  expect(shown).not.toContain("No confirmed new findings");
  expect(shown).not.toMatch(VERDICT);
});

it("lists new findings and ambiguous groups as text, with report markup left inert", () => {
  const html = render({ kind: "findings", count: 3, uncertain: 1, hidden: 1, scope, file: "r.json", shown: [
    { check: "policy", rule: "config-label", path: "src/config.ts", line: 10, group: null, count: 1 },
    { check: "policy", rule: "?img src=x onerror=alert(1)?", path: "src/a.ts", line: null, group: 1, count: 2 },
  ] });
  const shown = text(html);
  // Mixed: the confirmed part and the additional uncertain part are named apart.
  expect(shown).toContain("3 confirmed new findings on changed lines");
  expect(shown).toContain("src/config.ts:10");
  expect(shown).toContain("2 new, exact line unknown");
  expect(shown).toContain("1 more in the original reports");
  expect(shown).toContain("Up to 1 additional finding may be new");
  expect(shown).not.toContain("Up to 1 finding may be new");
  expect(html).not.toMatch(/<(a|img)\b|\shref="|\ssrc="/);
});

it("keeps the plain wording when nothing is uncertain, and has one polite status region", () => {
  const html = render({ kind: "findings", count: 1, uncertain: 0, hidden: 0, scope, file: "r.json", shown: [
    { check: "policy", rule: "config-label", path: "src/config.ts", line: 10, group: null, count: 1 }] });
  expect(text(html)).toContain("1 new finding on changed lines");
  expect(text(html)).not.toMatch(/confirmed|additional/);
  expect(html.match(/aria-live="polite"/g)).toHaveLength(1);
});
