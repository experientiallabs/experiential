import { useEffect, useRef, useState } from "react";
import { Copy, FolderOpen, PanelRight } from "lucide-react";
import { useT } from "../../locales/use-locale.js";
import { openMediaBeside } from "../knowledge-slots/panes.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { MediaViewer as Viewer, useToast } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { canCopyImage, problemText, voiceApi } from "./api.js";
import { closeViewer, openViewer, useMediaUrl, useViewer, type MediaItem } from "./media-store.js";
import { sizeLabel } from "./quote.js";

/**
 * The full view of a chat's pictures and clips, in the app's one media viewer: the prompt as the title,
 * the model and size under it, step through them, copy, save, show in folder or beside the chat.
 */
export function MediaViewer({ view }: { view: CrewView }) {
  const state = useViewer();
  const t = useT();
  const toast = useToast();
  // Feedback shows in the viewer's own header: a toast would sit under the viewer.
  const [notice, setNotice] = useState<string | null>(null);
  useEffect(() => { if (!notice) return; const timer = setTimeout(() => setNotice(null), 2500); return () => clearTimeout(timer); }, [notice]);
  const modelName = useModelName();
  const item = state ? state.items[state.index] : undefined;
  const { url, problem } = useMediaUrl(state?.conversationId ?? null, item?.path ?? "");
  // While the next file loads, the one before it stays on screen.
  const shown = useRef<{ index: number; url: string } | null>(null);
  if (state && url) shown.current = { index: state.index, url };
  if (!state) shown.current = null;
  // The chat changing closes the viewer.
  useEffect(() => { if (state && state.conversationId !== view.conversationId) closeViewer(); }, [view.conversationId, state]);
  useEffect(() => {
    if (!problem || !item) return;
    console.warn(`[voice] viewer ${item.path}: ${problem}`);
    toast.push(t("voice.viewer.failed"));
    closeViewer();
  }, [problem]);
  if (!state || !shown.current) return null;
  const conversationId = state.conversationId;
  const current = state.items[shown.current.index]!;
  const report = (error: unknown) => { console.warn(`[voice] viewer: ${problemText(error)}`); setNotice(t("voice.ui.actionFailed")); };
  const title = (entry: MediaItem) => entry.prompt?.trim() || (entry.kind === "video" ? t("voice.ui.clip") : t("voice.ui.image"));
  const items = state.items.map((entry, index) => ({
    kind: entry.kind === "video" ? "video" as const : "image" as const, src: index === shown.current!.index ? shown.current!.url : "", title: title(entry),
    meta: [entry.model ? modelName(entry.model) : "", entry.size ? sizeLabel(entry.size) : ""].filter(Boolean).join(" · ") || undefined,
  }));
  return <Viewer items={items} index={shown.current.index} onClose={closeViewer}
    onIndex={(index) => { const next = state.items[index]; if (next) openViewer(conversationId, state.items, next.path); }}
    onDownload={() => void voiceApi.saveMedia(conversationId, current.path).then((saved) => { if (saved) setNotice(t("voice.viewer.downloaded")); }, report)}
    actions={<>
      {notice && <span role="status" className="ui-media-count">{notice}</span>}
      {canCopyImage(current) && <button type="button" className="ui-media-button" aria-label={t("voice.viewer.copyImage")} title={t("voice.viewer.copyImage")}
        onClick={() => void voiceApi.copyImage(conversationId, current.path).then(() => setNotice(t("voice.viewer.copied")), () => setNotice(t("voice.viewer.copyFailed")))}><Copy size={16} /></button>}
      <button type="button" className="ui-media-button" aria-label={t("voice.common.showInFolder")} title={t("voice.common.showInFolder")}
        onClick={() => void window.desktop.reveal(conversationId, current.path).catch(report)}><FolderOpen size={16} /></button>
      <button type="button" className="ui-media-button" aria-label={t("knowledge.media.showBeside")} title={t("knowledge.media.showBeside")}
        onClick={() => { closeViewer(); openMediaBeside(conversationId, current); }}><PanelRight size={16} /></button>
    </>} />;
}
