import { useCallback, useEffect, useRef, useState } from "react";
import { ImagePlus, LoaderCircle, Play, X } from "lucide-react";
import { CLIP_FRAMES, MAX_ATTACHED_IMAGE_BYTES, MAX_ATTACHED_VIDEO_BYTES } from "../../../../crew-media.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { useComposerMenu } from "../../composer/accessory-menu.js";
import { problemText, voiceApi } from "./api.js";
import { mediaUrl, openViewer } from "./media-store.js";
import { t, useT } from "../../locales/use-locale.js";

/** Pictures waiting to go with the next message of the open chat, shared by the button and the strip. */
let pending: { conversationId: string | null; paths: string[]; uploading: number } = { conversationId: null, paths: [], uploading: 0 };
const listeners = new Set<() => void>();
const publish = (next: typeof pending) => { pending = next; for (const listener of listeners) listener(); };

function usePending(conversationId: string | null) {
  const [, setVersion] = useState(0);
  useEffect(() => { const listener = () => setVersion((version) => version + 1); listeners.add(listener); return () => { listeners.delete(listener); }; }, []);
  useEffect(() => {
    if (!conversationId) return;
    let current = true;
    void voiceApi.attachedImages(conversationId).then((paths) => { if (current) publish({ conversationId, paths, uploading: 0 }); }, () => {});
    return () => { current = false; };
  }, [conversationId]);
  useCrewFeatureEvent("voice", "attachments", (payload) => {
    if ((payload as { conversationId?: string }).conversationId === pending.conversationId) publish({ ...pending, paths: [] });
  });
  return pending.conversationId === conversationId ? pending : { conversationId, paths: [], uploading: 0 };
}

const isClip = (file: File) => file.type === "video/mp4" || file.type === "video/webm";
const isClipPath = (path: string) => /\.(mp4|webm)$/i.test(path);

/** Stills spread across a clip, as PNG files: drawn from a muted video element, never uploaded elsewhere. */
async function sampleStills(file: File): Promise<Uint8Array[]> {
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true; video.preload = "auto"; video.src = url;
  try {
    await new Promise<void>((resolve, reject) => { video.onloadedmetadata = () => resolve(); video.onerror = () => reject(new Error("unreadable")); });
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 768 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * scale); canvas.height = Math.round(video.videoHeight * scale);
    const stills: Uint8Array[] = [];
    for (let index = 0; index < CLIP_FRAMES; index += 1) {
      video.currentTime = (video.duration * (index + 0.5)) / CLIP_FRAMES;
      await new Promise<void>((resolve) => { video.onseeked = () => resolve(); });
      canvas.getContext("2d")!.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
      if (blob) stills.push(new Uint8Array(await blob.arrayBuffer()));
    }
    return stills;
  } finally { URL.revokeObjectURL(url); video.removeAttribute("src"); }
}

async function attach(view: CrewView, files: File[]) {
  const conversationId = view.conversationId;
  if (!conversationId) return;
  for (const file of files) {
    const video = isClip(file);
    if (!file.type.startsWith("image/") && !video) continue;
    if (file.size > (video ? MAX_ATTACHED_VIDEO_BYTES : MAX_ATTACHED_IMAGE_BYTES)) { view.report(file.name ? t("voice.attach.tooLarge", { name: file.name, size: video ? 100 : 10 }) : t("voice.attach.fileTooLarge", { size: video ? 100 : 10 })); continue; }
    publish({ ...pending, conversationId, uploading: pending.uploading + 1 });
    try {
      const path = await voiceApi.attachImage(conversationId, file.name || "pasted", new Uint8Array(await file.arrayBuffer()));
      if (pending.conversationId === conversationId) publish({ ...pending, paths: [...pending.paths, path] });
      // A model reads pictures, not clips: stills sampled across the clip go with it.
      if (video) {
        const stills = await sampleStills(file).catch(() => []);
        if (stills.length) await voiceApi.attachFrames(conversationId, path, stills).catch((error) => view.report(problemText(error)));
      }
    } catch (error) { view.report(problemText(error)); }
    finally { if (pending.conversationId === conversationId) publish({ ...pending, uploading: Math.max(0, pending.uploading - 1) }); }
  }
}

/**
 * Attaches a picture already in the chat (Edit image on a picture card): it goes with the next
 * message like a pasted one, and the message box takes focus for what to change.
 */
export async function attachChatPicture(view: CrewView, path: string): Promise<void> {
  const conversationId = view.conversationId;
  if (!conversationId) return;
  const { bytes, mimeType } = await voiceApi.readMedia(conversationId, path);
  await attach(view, [new File([new Uint8Array(bytes)], path.split("/").at(-1) ?? "picture", { type: mimeType || "image/png" })]);
  document.querySelector<HTMLTextAreaElement>("textarea[aria-label=Message]")?.focus();
}

/** "Attach pictures or clips" in the message box's "+" menu, and paste or drop of pictures into the message box. */
export function AttachButton({ view }: { view: CrewView }) {
  const input = useRef<HTMLInputElement>(null);
  const t = useT();
  const inMenu = useComposerMenu("voice-attach", [{ id: "voice-attach", label: t("voice.attach.button"), icon: <ImagePlus size={15} />, disabled: !view.conversationId, run: () => input.current?.click() }], 40);
  const onPaste = useCallback((event: ClipboardEvent) => {
    const target = event.target as HTMLElement | null;
    if (target?.getAttribute("aria-label") !== "Message") return;
    const files = [...event.clipboardData?.files ?? []].filter((file) => file.type.startsWith("image/") || isClip(file));
    if (!files.length) return;
    event.preventDefault();
    void attach(view, files);
  }, [view]);
  const onDrop = useCallback((event: DragEvent) => {
    const target = event.target as HTMLElement | null;
    if (!target?.closest("form")?.querySelector("textarea[aria-label=Message]")) return;
    const files = [...event.dataTransfer?.files ?? []].filter((file) => file.type.startsWith("image/") || isClip(file));
    if (!files.length) return;
    event.preventDefault();
    void attach(view, files);
  }, [view]);
  useEffect(() => {
    const over = (event: DragEvent) => { if ([...event.dataTransfer?.items ?? []].some((item) => item.type.startsWith("image/") || item.type.startsWith("video/"))) event.preventDefault(); };
    document.addEventListener("paste", onPaste);
    document.addEventListener("drop", onDrop);
    document.addEventListener("dragover", over);
    return () => { document.removeEventListener("paste", onPaste); document.removeEventListener("drop", onDrop); document.removeEventListener("dragover", over); };
  }, [onPaste, onDrop]);
  return <>
    {!inMenu && <button type="button" className="icon-button" aria-label={t("voice.attach.button")} title={t("voice.attach.button")} disabled={!view.conversationId} onClick={() => input.current?.click()}><ImagePlus size={15} /></button>}
    <input ref={input} type="file" hidden multiple accept="image/png,image/jpeg,image/gif,image/webp,video/mp4,video/webm" aria-label={t("voice.attach.choose")}
      onChange={(event) => { const files = [...event.target.files ?? []]; event.target.value = ""; void attach(view, files); }} />
  </>;
}

function Thumb({ conversationId, path, remove }: { conversationId: string; path: string; remove: () => void }) {
  const [url, setUrl] = useState<string | null>(null);
  const t = useT();
  const clip = isClipPath(path);
  // A clip plays on request: nothing is read until its preview opens.
  useEffect(() => { if (clip) return; let current = true; void mediaUrl(conversationId, path).then(({ url: next }) => { if (current) setUrl(next); }, () => {}); return () => { current = false; }; }, [conversationId, path, clip]);
  const name = path.split("/").at(-1) ?? path;
  return <span className="crew-attachment" title={name}>
    {clip ? <button type="button" className="crew-attachment-clip" aria-label={t("voice.attach.preview", { name })} onClick={() => openViewer(conversationId, [{ kind: "video", path, mimeType: "", bytes: 0, model: "" }], path)}><Play size={14} /></button>
      : url ? <img src={url} alt={name} /> : <span className="crew-attachment-empty" />}
    <button type="button" className="crew-attachment-remove" aria-label={t("voice.attach.remove", { name })} title={t("voice.attach.remove", { name })} onClick={remove}><X size={12} /></button>
  </span>;
}

/** The pictures that go with the next message, above the message box. */
export function AttachmentStrip({ view }: { view: CrewView }) {
  const state = usePending(view.conversationId);
  const t = useT();
  const conversationId = view.conversationId;
  if (!conversationId || (!state.paths.length && !state.uploading)) return null;
  return <div className="crew-attachments" aria-label={t("voice.attach.strip")}>
    {state.paths.map((path) => <Thumb key={path} conversationId={conversationId} path={path}
      remove={() => { publish({ ...pending, paths: pending.paths.filter((entry) => entry !== path) }); void voiceApi.detachImage(conversationId, path).catch((error) => view.report(problemText(error))); }} />)}
    {state.uploading > 0 && <span className="crew-attachment" role="status" aria-label={t("voice.attach.uploading")}><LoaderCircle size={14} className="animate-spin text-muted" /></span>}
  </div>;
}
