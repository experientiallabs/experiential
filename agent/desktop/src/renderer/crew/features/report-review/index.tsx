import { FileSearch } from "lucide-react";
import type { ReportReviewApi, ReportReviewResult } from "../../../../main/crew-features/report-review-types.js";
import { requestChat } from "../../chat/commands-bus.js";
import { t } from "../../locales/use-locale.js";
import { composerMenuItems } from "../../slots/composer.js";
import { openSidePane, sidePanes } from "../../slots/side-panes.js";
import { crewFeature } from "../../view.js";
import { ReportReviewBody } from "./ReportReviewBody.js";

/**
 * Review security reports: one opt-in action in the message box's "+" menu. The main process opens
 * the file picker and compares the reports; the pane beside the chat shows the sanitized result.
 */
const api = crewFeature<ReportReviewApi>("report-review");
const PANE = "report-review";
type Reviewed = Exclude<ReportReviewResult, { kind: "cancelled" }>;

async function review(conversationId: string): Promise<void> {
  const result = await api.review();
  if (result.kind === "cancelled") { requestChat({ type: "toast", text: t("reportReview.cancelled") }); return; }
  openSidePane(conversationId, PANE, result);
}

function start(conversationId: string | null): void {
  if (!conversationId) { requestChat({ type: "toast", text: t("reportReview.openChat") }); return; }
  void review(conversationId).catch((error: unknown) => requestChat({ type: "toast", text: error instanceof Error ? error.message : String(error) }));
}

composerMenuItems.register({
  id: "report-review",
  label: () => t("reportReview.menu"),
  hint: () => t("reportReview.menuHint"),
  icon: <FileSearch size={15} />,
  run: ({ conversationId }) => start(conversationId),
});

sidePanes.register({
  id: PANE,
  title: () => t("reportReview.title"),
  actions: ({ conversationId }) => <button type="button" className="button" onClick={() => start(conversationId)}>{t("reportReview.again")}</button>,
  render: ({ payload }) => <ReportReviewBody result={payload as Reviewed} />,
});
