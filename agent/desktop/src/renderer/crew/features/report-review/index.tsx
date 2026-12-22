import { FileSearch, FolderOpen } from "lucide-react";
import type { ReportReviewApi, ReportReviewResult } from "../../../../main/crew-features/report-review-types.js";
import { requestChat } from "../../chat/commands-bus.js";
import { t } from "../../locales/use-locale.js";
import { composerMenuItems } from "../../slots/composer.js";
import { openSidePane, sidePaneOf, sidePanes } from "../../slots/side-panes.js";
import { crewFeature } from "../../view.js";
import { ReportReviewBody } from "./ReportReviewBody.js";
import { technicalNow } from "../../discovery/gates.js";

/**
 * Review security reports: one opt-in action in the message box's "+" menu. The main process opens
 * the file picker and compares the reports; the pane beside the chat shows the sanitized result.
 */
const api = crewFeature<ReportReviewApi>("report-review");
const PANE = "report-review";
type Reviewed = Exclude<ReportReviewResult, { kind: "cancelled" }>;

/** The key of this feature's own toasts: a new one replaces the last, and a new result removes it. */
const TOAST = "report-review";
const toast = (text: string) => requestChat({ type: "toast", text, key: TOAST });

async function review(conversationId: string): Promise<void> {
  const result = await api.review();
  if (result.kind === "cancelled") {
    // Say whether the pane still shows an earlier file's result, so it is not mistaken for this one.
    const kept = sidePaneOf(conversationId)?.id === PANE;
    toast(t(kept ? "reportReview.cancelledKept" : "reportReview.cancelled"));
    return;
  }
  // The cancel notice of an earlier pick no longer applies; other features' toasts stay.
  requestChat({ type: "dismiss-toast", key: TOAST });
  openSidePane(conversationId, PANE, result);
}

function start(conversationId: string | null): void {
  if (!conversationId) { toast(t("reportReview.openChat")); return; }
  // A failure's own text can quote a path or report contents: the window shows a fixed line, the main process logs the rest.
  void review(conversationId).catch(() => toast(t("reportReview.failed")));
}

composerMenuItems.register({
  id: "report-review",
  label: () => t("reportReview.menu"),
  hint: () => t("reportReview.menuHint"),
  icon: <FileSearch size={15} />,
  // An expert tool: Advanced mode (or an install that shows everything).
  hidden: () => !technicalNow(),
  run: ({ conversationId }) => start(conversationId),
});

sidePanes.register({
  id: PANE,
  title: () => t("reportReview.title"),
  // An icon like the other panes' actions, so the title keeps its room at the narrowest width.
  actions: ({ conversationId }) => <button type="button" className="icon-button" aria-label={t("reportReview.again")} title={t("reportReview.again")} onClick={() => start(conversationId)}><FolderOpen size={15} /></button>,
  render: ({ payload }) => <ReportReviewBody result={payload as Reviewed} />,
});
