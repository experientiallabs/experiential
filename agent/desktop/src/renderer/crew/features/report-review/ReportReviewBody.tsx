import type { OfflineReview, ReportReviewResult, ReviewScope, ShownFinding } from "../../../../main/crew-features/report-review-types.js";
import { useEffect, useState } from "react";
import { useT } from "../../locales/use-locale.js";

/**
 * A polite status that speaks `text` once it changes. The pane remounts for each result, so the
 * region is rendered empty first and filled a frame later: a region born with its text is often silent.
 */
function Announce({ text }: { text: string }) {
  const [said, setSaid] = useState("");
  useEffect(() => {
    const frame = requestAnimationFrame(() => setSaid(text));
    return () => cancelAnimationFrame(frame);
  }, [text]);
  return <p className="sr-only" role="status" aria-live="polite">{said}</p>;
}

type Reviewed = Exclude<ReportReviewResult, { kind: "cancelled" }>;

/** What was compared: the checks, the changed lines and files, the revisions and the confidence. */
function Scope({ scope }: { scope: ReviewScope }) {
  const t = useT();
  return <section className="report-review-section" aria-label={t("reportReview.scope")}>
    <h3>{t("reportReview.scope")}</h3>
    <p>{t("reportReview.scopeChecks", { checks: scope.checks.join(", ") })}</p>
    <p>{t("reportReview.scopeLines", { count: scope.lines })} {t("reportReview.scopeFiles", { count: scope.files })}</p>
    {scope.base && scope.head && <p className="report-review-mono">{t("reportReview.scopeRevisions", { base: scope.base, head: scope.head })}</p>}
    <p>{t("reportReview.scopeConfidence")}</p>
  </section>;
}

/** What this review never checks, shown with every compared result. */
function Unverified() {
  const t = useT();
  return <section className="report-review-section" aria-label={t("reportReview.unverified")}>
    <h3>{t("reportReview.unverified")}</h3>
    <ul>
      <li>{t("reportReview.unverifiedSource")}</li>
      <li>{t("reportReview.unverifiedLines")}</li>
    </ul>
  </section>;
}

function Finding({ row }: { row: ShownFinding }) {
  const t = useT();
  return <li>
    <span className="report-review-mono">{row.line === null ? row.path : `${row.path}:${row.line}`}</span>
    <span className="report-review-rule">{row.check} / {row.rule}{row.line === null ? ` · ${t("reportReview.ambiguous", { count: row.count })}` : row.count > 1 ? ` · ${row.count}` : ""}</span>
  </li>;
}

/** The headline of a result: a plain statement, never a verdict badge. */
function headline(result: OfflineReview, t: ReturnType<typeof useT>): string {
  switch (result.kind) {
    case "invalid": return t("reportReview.invalid");
    case "incomplete": return t("reportReview.incomplete");
    case "uncertain": return t("reportReview.uncertain", { count: result.uncertain });
    // Mixed results say which part is confirmed, so the uncertain line below cannot read as a repeat.
    case "findings": return result.uncertain > 0 ? t("reportReview.foundConfirmed", { count: result.count }) : t("reportReview.found", { count: result.count });
    case "none": return t("reportReview.none");
  }
}

/**
 * One reviewed file. Every value is a sanitized string from the main process and is rendered as
 * text: no report HTML, no links, nothing that fetches. Zero findings always carries its scope,
 * and invalid or incomplete reports say that coverage is missing.
 */
export function ReportReviewBody({ result }: { result: Reviewed }) {
  const t = useT();
  const title = headline(result, t);
  return <div className="report-review" data-kind={result.kind}>
    {/* One polite announcement when a result arrives or replaces another; the heading stays a heading. */}
    <Announce text={`${result.file}: ${title}`} />
    <p className="report-review-file report-review-mono">{result.file}</p>
    <h2 className="report-review-headline">{title}</h2>
    {(result.kind === "invalid" || result.kind === "incomplete") && <>
      <p className="report-review-reason">{result.reason}</p>
      <p className="report-review-reason" data-coverage="missing">{t("reportReview.noCoverage")}</p>
    </>}
    {result.kind === "uncertain" && <p className="report-review-reason">{t("reportReview.uncertainWhy")}</p>}
    {result.kind === "findings" && <>
      <ul className="report-review-findings">{result.shown.map((row, index) => <Finding key={index} row={row} />)}</ul>
      {result.hidden > 0 && <p className="report-review-reason">{t("reportReview.hidden", { count: result.hidden })}</p>}
      {result.uncertain > 0 && <p className="report-review-reason">{t("reportReview.additional", { count: result.uncertain })}. {t("reportReview.uncertainWhy")}</p>}
    </>}
    {result.kind !== "invalid" && result.kind !== "incomplete" && <><Scope scope={result.scope} /><Unverified /></>}
    <p className="report-review-local">{t("reportReview.local")}</p>
  </div>;
}
