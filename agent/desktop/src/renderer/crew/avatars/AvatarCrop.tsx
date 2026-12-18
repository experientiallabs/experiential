import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { X } from "lucide-react";
import type { CrewAvatarShape } from "../../../shared.js";
import { t, useT } from "../locales/use-locale.js";

const VIEW = 240;
const OUT = 512;
/** A picture kept on the bot itself (a data URL) is 256 px and under the host's limit (about 300 KB). */
const INLINE = 256;
const MAX_DATA_URL = 400_000;
/** The crop shapes, each labelled in the window's language when read. */
export const SHAPES: { value: CrewAvatarShape; label: string }[] = (["circle", "rounded", "square"] as const).map((value) => ({ value, get label() { return t(`shellui.crop.shape.${value}`); } }));

/** The square as a WebP (JPEG where WebP is unavailable) data URL under the host's size limit. */
function inlinePicture(source: HTMLCanvasElement): string {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = INLINE;
  const context = canvas.getContext("2d")!;
  context.imageSmoothingQuality = "high";
  context.drawImage(source, 0, 0, INLINE, INLINE);
  for (const quality of [0.9, 0.8, 0.65, 0.5, 0.35]) {
    let url = canvas.toDataURL("image/webp", quality);
    if (!url.startsWith("data:image/webp")) url = canvas.toDataURL("image/jpeg", quality);
    if (url.length <= MAX_DATA_URL) return url;
  }
  throw new Error(t("shellui.crop.tooLarge"));
}

/**
 * The window's one picture cropper (the avatar picker's Upload picture and the Voice tab's): drag
 * or the arrow keys to move the picture, the slider, the scroll wheel or + and - to zoom, and a
 * shape for how it is drawn. `save` gets a 512 px PNG of the visible square and the same square as
 * a small data URL for a bot's own record.
 */
export function AvatarCrop({ file, shape: initialShape, close, save }: {
  file: File; shape: CrewAvatarShape; close: () => void; save: (png: Uint8Array, shape: CrewAvatarShape, dataUrl: string) => Promise<void> | void;
}) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [url] = useState(() => URL.createObjectURL(file));
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [offset, setOffset] = useState<{ x: number; y: number } | null>(null);
  const [shape, setShape] = useState<CrewAvatarShape>(initialShape);
  const [problem, setProblem] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const drag = useRef<{ x: number; y: number; from: { x: number; y: number } } | null>(null);
  useEffect(() => { dialog.current?.showModal(); return () => URL.revokeObjectURL(url); }, [url]);
  useEffect(() => {
    const picture = new Image();
    picture.onload = () => {
      if (picture.naturalWidth < 64 || picture.naturalHeight < 64) setProblem(t("shellui.crop.tooSmall"));
      else setImage(picture);
    };
    picture.onerror = () => setProblem(t("shellui.crop.unreadable"));
    picture.src = url;
  }, [url]);
  // The picture covers the square at zoom 1; the offset is kept inside its edges.
  const base = image ? VIEW / Math.min(image.naturalWidth, image.naturalHeight) : 1;
  const width = image ? image.naturalWidth * base * zoom : VIEW, height = image ? image.naturalHeight * base * zoom : VIEW;
  const clamp = (next: { x: number; y: number }) => ({ x: Math.min(0, Math.max(VIEW - width, next.x)), y: Math.min(0, Math.max(VIEW - height, next.y)) });
  const position = clamp(offset ?? { x: (VIEW - width) / 2, y: (VIEW - height) / 2 });
  const zoomTo = (next: number) => {
    const value = Math.min(4, Math.max(1, next));
    // Zoom around the middle of the square.
    const ratio = value / zoom;
    setOffset(clamp({ x: VIEW / 2 - (VIEW / 2 - position.x) * ratio, y: VIEW / 2 - (VIEW / 2 - position.y) * ratio }));
    setZoom(value);
  };
  const pointerDown = (event: ReactPointerEvent) => { event.currentTarget.setPointerCapture(event.pointerId); drag.current = { x: event.clientX, y: event.clientY, from: position }; };
  const pointerMove = (event: ReactPointerEvent) => { const start = drag.current; if (start) setOffset(clamp({ x: start.from.x + event.clientX - start.x, y: start.from.y + event.clientY - start.y })); };
  function key(event: KeyboardEvent<HTMLDivElement>) {
    const step = event.shiftKey ? 24 : 6;
    const moves: Record<string, { x: number; y: number }> = { ArrowLeft: { x: step, y: 0 }, ArrowRight: { x: -step, y: 0 }, ArrowUp: { x: 0, y: step }, ArrowDown: { x: 0, y: -step } };
    const delta = moves[event.key];
    if (delta) { event.preventDefault(); setOffset(clamp({ x: position.x + delta.x, y: position.y + delta.y })); }
    else if (event.key === "+" || event.key === "=") { event.preventDefault(); zoomTo(zoom + 0.1); }
    else if (event.key === "-" || event.key === "_") { event.preventDefault(); zoomTo(zoom - 0.1); }
  }
  async function done() {
    if (!image) return;
    setSaving(true); setProblem(null);
    try {
      const canvas = document.createElement("canvas");
      canvas.width = OUT; canvas.height = OUT;
      const scale = OUT / VIEW;
      canvas.getContext("2d")!.drawImage(image, position.x * scale, position.y * scale, width * scale, height * scale);
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
      if (!blob) throw new Error(t("shellui.crop.failed"));
      await save(new Uint8Array(await blob.arrayBuffer()), shape, inlinePicture(canvas));
    } catch (error) { setProblem((error as Error).message); setSaving(false); }
  }
  return <dialog ref={dialog} className="crew-dialog" aria-label={t("shellui.crop.title")} onClose={close}>
    <form method="dialog" onSubmit={(event) => { event.preventDefault(); void done(); }}>
      <header><h2>{t("shellui.crop.title")}</h2><button type="button" className="icon-button ml-auto" aria-label={t("crew.editor.close")} onClick={close}><X size={16} /></button></header>
      <div className="crew-fields items-center">
        <div className="crew-crop" data-shape={shape} style={{ width: VIEW, height: VIEW }} role="img" tabIndex={0} aria-label={t("shellui.crop.framing")}
          aria-describedby="crew-crop-hint" onKeyDown={key}
          onWheel={(event) => zoomTo(zoom * (event.deltaY < 0 ? 1.08 : 1 / 1.08))} onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={() => { drag.current = null; }}>
          {image && <img src={url} alt={t("shellui.crop.alt")} draggable={false} style={{ width, height, transform: `translate(${position.x}px, ${position.y}px)` }} />}
        </div>
        <p id="crew-crop-hint" className="text-[11px] text-muted">{t("shellui.crop.hint")}</p>
        <label className="crew-field w-full">{t("shellui.crop.zoom")}<input type="range" min={1} max={4} step={0.01} value={zoom} aria-label={t("shellui.crop.zoom")} onChange={(event) => zoomTo(Number(event.target.value))} /></label>
        <div className="appearance-options w-full" role="radiogroup" aria-label={t("shellui.look.shape")}>
          {SHAPES.map((option) => <label key={option.value} className="appearance-choice">
            <input type="radio" name="avatar-shape" checked={shape === option.value} onChange={() => setShape(option.value)} /><span>{option.label}</span>
          </label>)}
        </div>
        {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      </div>
      <footer><button type="button" className="button" onClick={close}>{t("common.cancel")}</button><button type="submit" className="button primary" disabled={!image || saving}>{saving ? t("shellui.settings.saving") : t("shellui.crop.use")}</button></footer>
    </form>
  </dialog>;
}
