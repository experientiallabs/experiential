import { useEffect, useState } from "react";
import { Copy, Download, ExternalLink, FolderOpen, Maximize2 } from "lucide-react";
import type { FilesApi, FilesPreview, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import { t, useT } from "../../locales/use-locale.js";
import { closeSidePane, openSidePane, sidePanes } from "../../slots/side-panes.js";
import type { SidePaneProps } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { Viewer, ViewerBoundary } from "../files/viewers.js";
import { problemText, voiceApi } from "../voice/api.js";
import { chatMedia, openViewer, useMediaUrl, type MediaItem } from "../voice/media-store.js";

const files = crewFeature<FilesApi>("files");
const baseName = (path: string) => path.split("/").at(-1) ?? path;

/** What the file pane shows: a file of the team folder, a bot's folder or a channel's. */
export interface FilePanePayload { root: FilesRootKey; path: string }
/** What the media pane shows: a picture or clip of the chat's folder. */
export interface MediaPanePayload { item: MediaItem }

/** Opens a file of the Files feature beside a conversation's chat. */
export const openFileBeside = (conversationId: string, payload: FilePanePayload) => openSidePane(conversationId, "files-preview", payload);
/** Shows a picture or clip beside the chat instead of the full-window viewer. */
export const openMediaBeside = (conversationId: string, item: MediaItem) => openSidePane(conversationId, "media", { item } satisfies MediaPanePayload);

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
      <button type="button" className="icon-button" aria-label={t("knowledge.pane.open")} title={t("knowledge.pane.open")} onClick={() => act(() => files.open(root, path))}><ExternalLink size={15} /></button>
      <button type="button" className="icon-button" aria-label={t("knowledge.pane.reveal")} title={t("knowledge.pane.reveal")} onClick={() => act(() => files.reveal(root, path))}><FolderOpen size={15} /></button>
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
  return <div className="knowledge-media" onWheel={(event) => { if (item.kind === "image") zoomTo(zoom * (event.deltaY < 0 ? 1.1 : 1 / 1.1)); }}>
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
    return <>
      <button type="button" className="icon-button" aria-label={t("knowledge.media.fullView")} title={t("knowledge.media.fullView")}
        onClick={() => { closeSidePane(conversationId, "media"); openViewer(conversationId, chatMedia(view.turns).some((entry) => entry.path === item.path) ? chatMedia(view.turns) : [item], item.path); }}><Maximize2 size={15} /></button>
      {item.kind === "image" && <button type="button" className="icon-button" aria-label={t("knowledge.media.copy")} title={t("knowledge.media.copy")}
        onClick={() => void voiceApi.copyImage(conversationId, item.path).catch(report)}><Copy size={15} /></button>}
      <button type="button" className="icon-button" aria-label={t("knowledge.media.download")} title={t("knowledge.media.download")}
        onClick={() => void voiceApi.saveMedia(conversationId, item.path).catch(report)}><Download size={15} /></button>
    </>;
  },
  render: (props) => <MediaBody key={(props.payload as MediaPanePayload).item.path} props={props} />,
});
