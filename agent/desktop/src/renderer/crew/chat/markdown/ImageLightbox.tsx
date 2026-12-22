import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Copy, ExternalLink, X } from "lucide-react";
import { arrowStep } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { webApi } from "./api.js";

/** One picture of a reply: what it shows (a data URL once loaded) and where it came from. */
export interface LightboxImage { url: string; source: string; alt: string }

/** Copies a picture (a data or blob URL) to the clipboard as an image. */
async function copyPicture(url: string): Promise<void> {
  const blob = await (await fetch(url)).blob();
  const png = blob.type === "image/png" ? blob : await new Promise<Blob>((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      const canvas = Object.assign(document.createElement("canvas"), { width: image.naturalWidth, height: image.naturalHeight });
      canvas.getContext("2d")!.drawImage(image, 0, 0);
      canvas.toBlob((made) => made ? resolve(made) : reject(new Error("unreadable")), "image/png");
    };
    image.onerror = () => reject(new Error("unreadable"));
    image.src = url;
  });
  // Through the app: the window session may not write the clipboard itself.
  const data = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("unreadable"));
    reader.readAsDataURL(png);
  });
  await webApi.copyImage(data);
}

/**
 * A reply's pictures, one at a time over the window: previous and next (the message's other loaded
 * pictures), Copy image, Open original (the https address in the browser) and close.
 */
export function ImageLightbox({ images, start, close }: { images: LightboxImage[]; start: number; close(): void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [index, setIndex] = useState(start);
  const [notice, setNotice] = useState<string | null>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  useEffect(() => setNotice(null), [index]);
  const image = images[index];
  if (!image) return null;
  const step = (delta: number) => setIndex((current) => (current + delta + images.length) % images.length);
  return <dialog ref={dialog} className="crew-viewer md-lightbox" aria-label={t("chatImages.viewer", { name: image.alt || t("chatImages.picture") })} onClose={close}
    onKeyDown={(event) => {
      const delta = arrowStep(event, { vertical: false });
      if (delta && images.length > 1) { event.preventDefault(); step(delta); }
    }}>
    <header className="crew-viewer-bar">
      <span className="min-w-0 truncate text-[13px] font-medium" title={image.source}>{image.alt || image.source}</span>
      {images.length > 1 && <span className="shrink-0 text-xs text-muted" aria-live="polite">{t("chatImages.position", { index: index + 1, count: images.length })}</span>}
      <span className="ms-auto flex shrink-0 items-center gap-1">
        {notice && <span role="status" className="me-2 text-xs text-muted">{notice}</span>}
        <button type="button" className="icon-button" aria-label={t("chatImages.copy")} title={t("chatImages.copy")}
          onClick={() => void copyPicture(image.url).then(() => setNotice(t("chatImages.copied")), () => setNotice(t("chatImages.copyFailed")))}><Copy size={16} /></button>
        {/^https:\/\//i.test(image.source) && <button type="button" className="icon-button" aria-label={t("chatImages.original")} title={t("chatImages.original")}
          onClick={() => void webApi.openLink(image.source).catch(() => setNotice(t("chatImages.openFailed")))}><ExternalLink size={16} /></button>}
        <button type="button" className="icon-button" aria-label={t("chatImages.close")} onClick={() => dialog.current?.close()}><X size={18} /></button>
      </span>
    </header>
    <div className="crew-viewer-stage" onClick={(event) => { if (event.target === event.currentTarget) dialog.current?.close(); }}>
      {images.length > 1 && <button type="button" className="crew-viewer-step" data-side="left" aria-label={t("chatImages.previous")} onClick={() => step(-1)}><ChevronLeft size={20} /></button>}
      <img src={image.url} alt={image.alt} draggable={false} />
      {images.length > 1 && <button type="button" className="crew-viewer-step" data-side="right" aria-label={t("chatImages.next")} onClick={() => step(1)}><ChevronRight size={20} /></button>}
    </div>
  </dialog>;
}
