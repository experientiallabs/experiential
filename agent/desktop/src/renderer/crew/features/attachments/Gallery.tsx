import { useEffect, useMemo, useState } from "react";
import { Play } from "lucide-react";
import type { Turn } from "../../../../shared.js";
import type { Attachment, AttachmentsApi } from "../../../../main/crew-features/attachments.js";
import { replyText } from "../../chat/message-model.js";
import { openFilePane } from "../../chat/cards/index.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { AudioPlayer } from "../voice/MediaCards.js";
import { chatMedia, useMediaUrl, type MediaItem } from "../voice/media-store.js";
import { openMediaBeside } from "../knowledge-slots/panes.js";
import { namedPaths } from "./paths.js";

export const attachmentsApi = crewFeature<AttachmentsApi>("attachments");
/** Items shown before "Show N more". */
export const GALLERY_SHOWN = 6;
const baseName = (path: string) => path.split("/").at(-1) ?? path;

/** "12 KB" */
export function sizeOf(bytes: number | undefined): string {
  if (bytes === undefined) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/** A picture or clip of the gallery as the media pane and viewer take it. */
export const mediaItem = (entry: Attachment): MediaItem => ({ kind: entry.kind as MediaItem["kind"], path: entry.path, mimeType: "", bytes: entry.size ?? 0, model: "" });

// Looked up once per reply and conversation for the session: a finished reply does not change.
const looked = new Map<string, Promise<Attachment[]>>();
function useAttachments(conversationId: string | null, turn: Turn, running: boolean): Attachment[] {
  const [found, setFound] = useState<Attachment[]>([]);
  const text = running ? "" : replyText(turn.events);
  useEffect(() => {
    if (!conversationId || !text) { setFound([]); return; }
    const paths = namedPaths(text);
    if (!paths.length) { setFound([]); return; }
    const key = `${conversationId}\n${turn.id}`;
    let job = looked.get(key);
    if (!job) { job = attachmentsApi.describe(conversationId, paths); job.catch(() => looked.delete(key)); looked.set(key, job); }
    let current = true;
    void job.then((entries) => { if (current) setFound(entries); }, () => { if (current) setFound([]); });
    return () => { current = false; };
  }, [conversationId, turn.id, text]);
  return found;
}

function Thumb({ conversationId, entry, open }: { conversationId: string; entry: Attachment; open(): void }) {
  const t = useT();
  const { url } = useMediaUrl(conversationId, entry.path);
  return <button type="button" className="crew-attach-thumb" aria-label={t("attach.open", { name: baseName(entry.path) })} title={entry.path} onClick={open}>
    {url ? <img src={url} alt="" /> : <span className="crew-attach-kind">{t("attach.image")}</span>}
  </button>;
}

function Clip({ conversationId, entry, beside }: { conversationId: string; entry: Attachment; beside(): void }) {
  const t = useT();
  const [requested, setRequested] = useState(false);
  const { url, problem } = useMediaUrl(requested ? conversationId : null, entry.path);
  return <div className="crew-attach-clip" aria-label={baseName(entry.path)} role="group">
    {!requested ? <span className="crew-attach-request">
        <button type="button" className="button" onClick={() => setRequested(true)}><Play size={14} aria-hidden="true" />{t("knowledge.media.loadVideo")}</button>
        <span className="crew-card-meta">{t("knowledge.media.onRequest")}</span>
        <button type="button" className="crew-card-link" onClick={beside}>{t("knowledge.media.playBeside")}</button>
      </span>
      : url ? <video src={url} controls autoPlay preload="metadata" aria-label={baseName(entry.path)} />
      : <span className="crew-card-meta">{problem ? t("knowledge.media.unplayable") : t("knowledge.pane.loading")}</span>}
  </div>;
}

function Sound({ conversationId, entry }: { conversationId: string; entry: Attachment }) {
  const t = useT();
  const [requested, setRequested] = useState(false);
  const { url } = useMediaUrl(requested ? conversationId : null, entry.path);
  if (!requested) return <button type="button" className="crew-attach-row" onClick={() => setRequested(true)}>
    <Play size={13} aria-hidden="true" /><span className="truncate">{t("attach.play", { name: baseName(entry.path) })}</span><span className="crew-card-meta">{sizeOf(entry.size)}</span>
  </button>;
  return <AudioPlayer src={url} label={baseName(entry.path)} />;
}

function Folder({ conversationId, entry }: { conversationId: string; entry: Attachment }) {
  const t = useT();
  return <div className="crew-attach-folder" role="group" aria-label={t("attach.folder", { name: entry.path })}>
    <span className="crew-attach-folder-name">{entry.path}/</span>
    {entry.entries?.length ? <ul>
      {entry.entries.map((name) => <li key={name}>{name.endsWith("/") ? <span className="crew-card-meta">{name}</span>
        : <button type="button" className="crew-attach-entry" onClick={() => openFilePane(conversationId, `${entry.path}/${name}`)}>{name}</button>}</li>)}
    </ul> : <span className="crew-card-meta">{t("attach.folderEmpty")}</span>}
    {entry.more && <span className="crew-card-meta">{t("attach.firstFiles")}</span>}
  </div>;
}

/** The files a finished reply names, under it: pictures, clips, sounds, files and folders of the chat's folder. */
export function AttachmentGallery({ turn, running, view }: { turn: Turn; running: boolean; view: CrewView }) {
  const t = useT();
  const conversationId = view.conversationId;
  const all = useAttachments(conversationId, turn, running);
  const [expanded, setExpanded] = useState(false);
  // Pictures and clips a media tool made already have their own cards in this reply.
  const made = useMemo(() => new Set(chatMedia([turn]).map((item) => item.path)), [turn]);
  const entries = all.filter((entry) => !made.has(entry.path));
  if (!conversationId || !entries.length) return null;
  const shown = expanded ? entries : entries.slice(0, GALLERY_SHOWN);
  const hidden = entries.length - shown.length;
  const media = entries.filter((entry) => entry.kind === "image" || entry.kind === "video").map(mediaItem);
  const beside = (entry: Attachment) => openMediaBeside(conversationId, mediaItem(entry), media);
  const images = shown.filter((entry) => entry.kind === "image");
  const rest = shown.filter((entry) => entry.kind !== "image");
  return <section className="crew-attach" aria-label={t("attach.label")}>
    <p className="crew-card-meta">{t("attach.count", { count: entries.length })}</p>
    {images.length > 0 && <div className="crew-attach-grid">
      {images.map((entry) => <Thumb key={entry.path} conversationId={conversationId} entry={entry} open={() => beside(entry)} />)}
    </div>}
    {rest.map((entry) => entry.kind === "video" ? <Clip key={entry.path} conversationId={conversationId} entry={entry} beside={() => beside(entry)} />
      : entry.kind === "audio" ? <Sound key={entry.path} conversationId={conversationId} entry={entry} />
      : entry.kind === "folder" ? <Folder key={entry.path} conversationId={conversationId} entry={entry} />
      : <button key={entry.path} type="button" className="crew-attach-row" title={entry.path} onClick={() => openFilePane(conversationId, entry.path)}>
          <span className="truncate">{entry.path}</span><span className="crew-card-meta">{sizeOf(entry.size)}</span>
        </button>)}
    {(hidden > 0 || expanded) && entries.length > GALLERY_SHOWN && <button type="button" className="crew-card-link self-start" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
      {expanded ? t("attach.showLess") : t("attach.showMore", { count: hidden })}
    </button>}
  </section>;
}
