import { useCallback, useEffect, useRef, useState } from "react";
import { ImagePlus, LoaderCircle, X } from "lucide-react";
import { MAX_ATTACHED_IMAGE_BYTES } from "../../../../crew-media.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { problemText, voiceApi } from "./api.js";
import { mediaUrl } from "./media-store.js";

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

async function attach(view: CrewView, files: File[]) {
  const conversationId = view.conversationId;
  if (!conversationId) return;
  for (const file of files) {
    if (!file.type.startsWith("image/")) continue;
    if (file.size > MAX_ATTACHED_IMAGE_BYTES) { view.report(`${file.name || "The image"} is larger than 10 MB.`); continue; }
    publish({ ...pending, conversationId, uploading: pending.uploading + 1 });
    try {
      const path = await voiceApi.attachImage(conversationId, file.name || "pasted", new Uint8Array(await file.arrayBuffer()));
      if (pending.conversationId === conversationId) publish({ ...pending, paths: [...pending.paths, path] });
    } catch (error) { view.report(problemText(error)); }
    finally { if (pending.conversationId === conversationId) publish({ ...pending, uploading: Math.max(0, pending.uploading - 1) }); }
  }
}

/** The picture button beside the model name, and paste or drop of pictures into the message box. */
export function AttachButton({ view }: { view: CrewView }) {
  const input = useRef<HTMLInputElement>(null);
  const onPaste = useCallback((event: ClipboardEvent) => {
    const target = event.target as HTMLElement | null;
    if (target?.getAttribute("aria-label") !== "Message") return;
    const files = [...event.clipboardData?.files ?? []].filter((file) => file.type.startsWith("image/"));
    if (!files.length) return;
    event.preventDefault();
    void attach(view, files);
  }, [view]);
  const onDrop = useCallback((event: DragEvent) => {
    const target = event.target as HTMLElement | null;
    if (!target?.closest("form")?.querySelector("textarea[aria-label=Message]")) return;
    const files = [...event.dataTransfer?.files ?? []].filter((file) => file.type.startsWith("image/"));
    if (!files.length) return;
    event.preventDefault();
    void attach(view, files);
  }, [view]);
  useEffect(() => {
    const over = (event: DragEvent) => { if ([...event.dataTransfer?.items ?? []].some((item) => item.type.startsWith("image/"))) event.preventDefault(); };
    document.addEventListener("paste", onPaste);
    document.addEventListener("drop", onDrop);
    document.addEventListener("dragover", over);
    return () => { document.removeEventListener("paste", onPaste); document.removeEventListener("drop", onDrop); document.removeEventListener("dragover", over); };
  }, [onPaste, onDrop]);
  return <>
    <button type="button" className="icon-button" aria-label="Attach images" title="Attach images" disabled={!view.conversationId} onClick={() => input.current?.click()}><ImagePlus size={15} /></button>
    <input ref={input} type="file" hidden multiple accept="image/png,image/jpeg,image/gif,image/webp" aria-label="Choose images"
      onChange={(event) => { const files = [...event.target.files ?? []]; event.target.value = ""; void attach(view, files); }} />
  </>;
}

function Thumb({ conversationId, path, remove }: { conversationId: string; path: string; remove: () => void }) {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => { let current = true; void mediaUrl(conversationId, path).then(({ url: next }) => { if (current) setUrl(next); }, () => {}); return () => { current = false; }; }, [conversationId, path]);
  const name = path.split("/").at(-1) ?? path;
  return <span className="crew-attachment" title={name}>
    {url ? <img src={url} alt={name} /> : <span className="crew-attachment-empty" />}
    <button type="button" aria-label={`Remove ${name}`} onClick={remove}><X size={11} /></button>
  </span>;
}

/** The pictures that go with the next message, above the message box. */
export function AttachmentStrip({ view }: { view: CrewView }) {
  const state = usePending(view.conversationId);
  const conversationId = view.conversationId;
  if (!conversationId || (!state.paths.length && !state.uploading)) return null;
  return <div className="crew-attachments" aria-label="Attached images">
    {state.paths.map((path) => <Thumb key={path} conversationId={conversationId} path={path}
      remove={() => { publish({ ...pending, paths: pending.paths.filter((entry) => entry !== path) }); void voiceApi.detachImage(conversationId, path).catch((error) => view.report(problemText(error))); }} />)}
    {state.uploading > 0 && <span className="crew-attachment" role="status" aria-label="Uploading"><LoaderCircle size={14} className="animate-spin text-muted" /></span>}
  </div>;
}
