import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Copy, Download, ExternalLink, FolderOpen, Maximize2 } from "lucide-react";
import type { AttachmentsApi } from "../../../../main/crew-features/attachments.js";
import type { FilesApi, FilesPreview, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import { arrowStep, IconButton } from "../../../ui/index.js";
import { t, useT } from "../../locales/use-locale.js";
import { closeSidePane, openSidePane, sidePanes } from "../../slots/side-panes.js";
import type { SidePaneProps } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { Viewer, ViewerBoundary } from "../files/viewers.js";
import { canCopyImage, problemText, voiceApi } from "../voice/api.js";
import { chatMedia, openViewer, useMediaUrl, type MediaItem } from "../voice/media-store.js";

const files = crewFeature<FilesApi>("files");
const attachments = crewFeature<AttachmentsApi>("attachments");
const baseName = (path: string) => path.split("/").at(-1) ?? path;

/** What the file pane shows: a file of the team folder, a bot's folder or a channel's. */
export interface FilePanePayload { root: FilesRootKey; path: string }
/** What the media pane shows: a picture or clip of the chat's folder, and the list it steps through (default: the chat's media). */
export interface MediaPanePayload { item: MediaItem; items?: MediaItem[] }

/** Opens a file of the Files feature beside a conversation's chat. */
export const openFileBeside = (conversationId: string, payload: FilePanePayload) => openSidePane(conversationId, "files-preview", payload);
/** Shows a picture or clip beside the chat instead of the full-window viewer. */
export const openMediaBeside = (conversationId: string, item: MediaItem, items?: MediaItem[]) =>
  openSidePane(conversationId, "media", { item, ...(items ? { items } : {}) } satisfies MediaPanePayload);
/** The pictures and clips the pane steps through, and where its item sits among them. */
function mediaList(props: SidePaneProps): { list: MediaItem[]; index: number } {
  const { item, items } = props.payload as MediaPanePayload;
  const all = items ?? chatMedia(props.view.turns);
  const index = all.findIndex((entry) => entry.path === item.path);
  return index < 0 ? { list: [item], index: 0 } : { list: all, index };
}

function FileBody({ payload }: { payload: FilePanePayload }) {
  const t = useT();
  const [preview, setPreview] = useState<FilesPreview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [sheet, setSheet] = useState(0);
  useEffect(() => {
    let current = true;
    setProblem(null);
    void files.preview(payload.root, payload.path, sheet).then((read) => { if (current) setPreview(read); }, (error: Error) => { if (current) { setPreview(null); setProblem(problemText(error)); } });
    return () => { current = false; };
  }, [payload.root, payload.path, sheet]);
  return <div className="files-preview-body knowledge-pane-body">
    {problem ? <p role="alert" className="files-note">{problem}</p>
      : !preview ? <p className="files-note">{t("knowledge.pane.loading")}</p>
      : <ViewerBoundary resetKey={`${payload.root}/${payload.path}`}><Viewer preview={preview} wrap formatted commentLine={() => {}} selectSheet={setSheet} /></ViewerBoundary>}
  </div>;
}

sidePanes.register({
  id: "files-preview",
  title: ({ payload }) => baseName((payload as FilePanePayload).path),
  closeLabel: () => t("knowledge.pane.closePreview"),
  actions: ({ payload, view }) => {
    const { root, path } = payload as FilePanePayload;
    const act = (action: () => Promise<unknown>) => void action().catch((error) => view.report(problemText(error)));
    return <>
      <IconButton label={t("knowledge.pane.open")} icon={<ExternalLink size={15} />} onClick={() => act(() => files.open(root, path))} />
      <IconButton label={t("knowledge.pane.reveal")} icon={<FolderOpen size={15} />} onClick={() => act(() => files.reveal(root, path))} />
    </>;
  },
  render: ({ payload }) => <FileBody key={`${(payload as FilePanePayload).root}/${(payload as FilePanePayload).path}`} payload={payload as FilePanePayload} />,
});

const MIN_ZOOM = 1, MAX_ZOOM = 6;
function MediaBody({ props }: { props: SidePaneProps }) {
  const t = useT();
  const { item } = props.payload as MediaPanePayload;
  const { url, problem } = useMediaUrl(props.conversationId, item.path);
  const [zoom, setZoom] = useState(1);
  const zoomTo = (next: number) => setZoom(Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, next)));
  const name = baseName(item.path);
  if (problem) return <p role="alert" className="files-note knowledge-pane-body">{t("knowledge.media.unplayable")}</p>;
  if (!url) return <p className="files-note knowledge-pane-body">{t("knowledge.pane.loading")}</p>;
  const { list, index } = mediaList(props);
  const step = (delta: number) => {
    openMediaBeside(props.conversationId, list[(index + delta + list.length) % list.length]!, (props.payload as MediaPanePayload).items);
    // The pane redraws for the next item: keep focus on the same arrow.
    requestAnimationFrame(() => document.querySelector<HTMLElement>(`[data-pane="media"] .knowledge-media-step[data-side="${delta > 0 ? "right" : "left"}"]`)?.focus());
  };
  return <div className="knowledge-media" onWheel={(event) => { if (item.kind === "image") zoomTo(zoom * (event.deltaY < 0 ? 1.1 : 1 / 1.1)); }}
    onKeyDown={(event) => { if (list.length > 1 && (event.key === "ArrowLeft" || event.key === "ArrowRight") && !(event.target as HTMLElement).closest("video, audio")) { event.preventDefault(); step(arrowStep(event, { vertical: false })); } }}>
    {list.length > 1 && <IconButton className="knowledge-media-step" data-side="left" label={t("attach.previous")} icon={<ChevronLeft size={18} />} onClick={() => step(-1)} />}
    {list.length > 1 && <IconButton className="knowledge-media-step" data-side="right" label={t("attach.next")} icon={<ChevronRight size={18} />} onClick={() => step(1)} />}
    {item.kind === "video" ? <video src={url} controls aria-label={name} />
      : item.kind === "audio" ? <audio src={url} controls aria-label={name} />
      : <img src={url} alt={name} title={t("knowledge.media.zoomHint")} style={{ transform: `scale(${zoom})` }} onDoubleClick={() => zoomTo(zoom > 1 ? 1 : 2)} />}
    {zoom > 1 && <button type="button" className="crew-viewer-zoom" onClick={() => setZoom(1)}>{t("knowledge.media.zoomBack", { percent: Math.round(zoom * 100) })}</button>}
  </div>;
}

sidePanes.register({
  id: "media",
  title: ({ payload }) => baseName((payload as MediaPanePayload).item.path),
  closeLabel: () => t("knowledge.pane.closePreview"),
  actions: (props) => {
    const { item } = props.payload as MediaPanePayload;
    const { conversationId, view } = props;
    const report = (error: unknown) => view.report(problemText(error));
    const { list, index } = mediaList(props);
    return <>
      {list.length > 1 && <span className="crew-card-meta me-1 shrink-0" aria-live="polite">{t("attach.position", { index: index + 1, total: list.length })}</span>}
      <IconButton label={t("attach.openOriginal")} icon={<ExternalLink size={15} />} onClick={() => void attachments.open(conversationId, item.path).catch(report)} />
      <IconButton label={t("knowledge.media.fullView")} icon={<Maximize2 size={15} />} onClick={() => { closeSidePane(conversationId, "media"); openViewer(conversationId, list, item.path); }} />
      {canCopyImage(item) && <IconButton label={t("knowledge.media.copy")} icon={<Copy size={15} />} onClick={() => void voiceApi.copyImage(conversationId, item.path).catch(report)} />}
      <IconButton label={t("knowledge.media.download")} icon={<Download size={15} />} onClick={() => void voiceApi.saveMedia(conversationId, item.path).catch(report)} />
    </>;
  },
  render: (props) => <MediaBody key={(props.payload as MediaPanePayload).item.path} props={props} />,
});
