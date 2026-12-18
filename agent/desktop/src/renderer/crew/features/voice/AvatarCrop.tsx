import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { X } from "lucide-react";
import type { CrewAvatarShape } from "../../../../shared.js";

const VIEW = 240;
const OUT = 512;
export const SHAPES: { value: CrewAvatarShape; label: string }[] = [{ value: "circle", label: "Circle" }, { value: "rounded", label: "Rounded" }, { value: "square", label: "Square" }];

/**
 * Crops an uploaded picture to a square: drag to move it, the slider or the scroll wheel to zoom,
 * and a shape for how it is drawn. Saves a 512 px PNG of the visible square.
 */
export function AvatarCrop({ file, shape: initialShape, close, save }: {
  file: File; shape: CrewAvatarShape; close: () => void; save: (png: Uint8Array, shape: CrewAvatarShape) => Promise<void>;
}) {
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
      if (picture.naturalWidth < 64 || picture.naturalHeight < 64) setProblem("Pick a picture at least 64 pixels wide.");
      else setImage(picture);
    };
    picture.onerror = () => setProblem("This picture could not be read. Pick a PNG, JPEG, GIF or WebP picture.");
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
  async function done() {
    if (!image) return;
    setSaving(true); setProblem(null);
    try {
      const canvas = document.createElement("canvas");
      canvas.width = OUT; canvas.height = OUT;
      const scale = OUT / VIEW;
      canvas.getContext("2d")!.drawImage(image, position.x * scale, position.y * scale, width * scale, height * scale);
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
      if (!blob) throw new Error("The picture could not be cropped.");
      await save(new Uint8Array(await blob.arrayBuffer()), shape);
    } catch (error) { setProblem((error as Error).message); setSaving(false); }
  }
  return <dialog ref={dialog} className="crew-dialog" aria-label="Crop the picture" onClose={close}>
    <form method="dialog" onSubmit={(event) => { event.preventDefault(); void done(); }}>
      <header><h2>Crop the picture</h2><button type="button" className="icon-button ml-auto" aria-label="Close" onClick={close}><X size={16} /></button></header>
      <div className="crew-fields items-center">
        <div className="crew-crop" data-shape={shape} style={{ width: VIEW, height: VIEW }}
          onWheel={(event) => zoomTo(zoom * (event.deltaY < 0 ? 1.08 : 1 / 1.08))} onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={() => { drag.current = null; }}>
          {image && <img src={url} alt="The picture to crop" draggable={false} style={{ width, height, transform: `translate(${position.x}px, ${position.y}px)` }} />}
        </div>
        <label className="crew-field w-full">Zoom<input type="range" min={1} max={4} step={0.01} value={zoom} aria-label="Zoom" onChange={(event) => zoomTo(Number(event.target.value))} /></label>
        <div className="appearance-options w-full" role="radiogroup" aria-label="Shape">
          {SHAPES.map((option) => <label key={option.value} className="appearance-choice">
            <input type="radio" name="avatar-shape" checked={shape === option.value} onChange={() => setShape(option.value)} /><span>{option.label}</span>
          </label>)}
        </div>
        {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      </div>
      <footer><button type="button" className="button" onClick={close}>Cancel</button><button type="submit" className="button primary" disabled={!image || saving}>{saving ? "Saving..." : "Use picture"}</button></footer>
    </form>
  </dialog>;
}
