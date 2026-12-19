import { basename } from "node:path";
import { reviewReportFile } from "../../../../src/cyber/offline.js";
import { label } from "../../../../src/cyber/pr.js";
import type { ReportReviewApi, ReportReviewResult } from "./report-review-types.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/**
 * Review security reports: compares base and head diagnostic reports (SARIF or normalized) the
 * person picks, entirely in this process. The renderer cannot name a path: the picker runs here,
 * and only a sanitized result goes back. No model, no tool for bots, no network, no scanning.
 */
export async function reviewPickedReports(ctx: Pick<CrewFeatureContext, "app">): Promise<ReportReviewResult> {
  const [path] = await ctx.app.pickFiles({ title: "Review security reports", filters: [{ name: "Report JSON", extensions: ["json", "sarif"] }] });
  if (!path) return { kind: "cancelled" };
  const result = await reviewReportFile(path);
  return { ...result, file: label(basename(path), 64) };
}

export const reportReview = defineCrewFeature<ReportReviewApi>({
  id: "report-review",
  title: "Review security reports",
  handlers: {
    // A fixed-purpose call: arguments from the window are ignored, so it can never choose a path.
    review: async (ctx) => reviewPickedReports(ctx),
  },
});
