import type { OfflineReview } from "../../../../src/cyber/offline.js";

export type { OfflineReview, ReviewScope } from "../../../../src/cyber/offline.js";
export type { ShownFinding } from "../../../../src/cyber/pr.js";

/**
 * The one result the window receives: the person cancelled the picker, or the offline review of the
 * file they chose with its sanitized name. Never the file's contents, a path or any report text.
 */
export type ReportReviewResult = { kind: "cancelled" } | (OfflineReview & { file: string });

/** The report-review feature's renderer API (`desktop:crew-report-review:<name>`). */
export interface ReportReviewApi {
  /** Opens a file picker in the main process and reviews the chosen file there; takes no arguments. */
  review(): Promise<ReportReviewResult>;
}
