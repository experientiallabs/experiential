import { useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { crewColors, type CrewAvatar, type CrewBot, type CrewColor } from "../../../shared.js";
import { BotAvatar } from "../Avatar.js";
import { clampPan, clampZoom, cropRect, MAX_ZOOM, MIN_ZOOM, placement, type Pan, type Size } from "./framing.js";

const PREVIEW = 168;
const OUTPUT = 256;
/** The host refuses avatar data URLs longer than this (about 300 KB of picture). */
const MAX_DATA_URL = 400_000;
const ACCEPT = "image/png,image/jpeg,image/webp";

/** Draws the framed square at 256x256 and exports WebP (JPEG where WebP is unavailable) under the host's size limit. */
function exportPicture(image: HTMLImageElement, size: Size, zoom: number, pan: Pan): string {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = OUTPUT;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Could not prepare the picture.");
  const crop = cropRect(size, PREVIEW, zoom, pan);
  context.imageSmoothingQuality = "high";
  context.drawImage(image, crop.x, crop.y, crop.size, crop.size, 0, 0, OUTPUT, OUTPUT);
  for (const quality of [0.9, 0.8, 0.65, 0.5, 0.35]) {
    let url = canvas.toDataURL("image/webp", quality);
    if (!url.startsWith("data:image/webp")) url = canvas.toDataURL("image/jpeg", quality);
    if (url.length <= MAX_DATA_URL) return url;
  }
  throw new Error("The picture is too large. Choose a smaller one.");
}

interface Loaded { image: HTMLImageElement; size: Size; url: string }

function Framing({ loaded, cancel, use }: { loaded: Loaded; cancel(): void; use(dataUrl: string): void }) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<Pan>({ x: 0, y: 0 });
  const [problem, setProblem] = useState("");
  const drag = useRef<{ x: number; y: number; pan: Pan } | null>(null);
  const area = useRef<HTMLDivElement>(null);
  const hint = useId();
  useEffect(() => { area.current?.focus(); }, []);
  const update = (nextZoom: number, nextPan: Pan) => {
    const zoomed = clampZoom(nextZoom);
    setZoom(zoomed);
    setPan(clampPan(loaded.size, PREVIEW, zoomed, nextPan));
  };
  const place = placement(loaded.size, PREVIEW, zoom, pan);
  function down(event: ReactPointerEvent<HTMLDivElement>) {
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { x: event.clientX, y: event.clientY, pan };
  }
  function move(event: ReactPointerEvent<HTMLDivElement>) {
    const start = drag.current;
    if (start) update(zoom, { x: start.pan.x + event.clientX - start.x, y: start.pan.y + event.clientY - start.y });
  }
  function key(event: KeyboardEvent<HTMLDivElement>) {
    const step = event.shiftKey ? 24 : 6;
    const moves: Record<string, Pan> = { ArrowLeft: { x: -step, y: 0 }, ArrowRight: { x: step, y: 0 }, ArrowUp: { x: 0, y: -step }, ArrowDown: { x: 0, y: step } };
    const delta = moves[event.key];
    if (delta) { event.preventDefault(); update(zoom, { x: pan.x + delta.x, y: pan.y + delta.y }); }
    else if (event.key === "+" || event.key === "=") { event.preventDefault(); update(zoom + 0.1, pan); }
    else if (event.key === "-" || event.key === "_") { event.preventDefault(); update(zoom - 0.1, pan); }
  }
  function confirm() {
    setProblem("");
    try { use(exportPicture(loaded.image, loaded.size, zoom, pan)); } catch (error) { setProblem((error as Error).message); }
  }
  return <div className="crew-avatar-framing">
    <div ref={area} className="crew-avatar-frame" role="img" tabIndex={0} aria-label="Picture framing" aria-describedby={hint}
      style={{ width: PREVIEW, height: PREVIEW }} onPointerDown={down} onPointerMove={move}
      onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }} onKeyDown={key}
      onWheel={(event) => update(zoom + (event.deltaY < 0 ? 0.08 : -0.08), pan)}>
      <img src={loaded.url} alt="" draggable={false} style={{ left: place.left, top: place.top, width: place.width, height: place.height }} />
    </div>
    <p id={hint} className="crew-avatar-hint">Drag to move. Arrow keys move, + and - zoom.</p>
    <label className="crew-avatar-zoom">Zoom
      <input type="range" min={MIN_ZOOM} max={MAX_ZOOM} step={0.01} value={zoom} onChange={(event) => update(Number(event.target.value), pan)} />
      <span aria-hidden="true">{Math.round(zoom * 100)}%</span>
    </label>
    {problem && <p role="alert" className="crew-settings-error">{problem}</p>}
    <div className="crew-avatar-actions">
      <button type="button" className="button" onClick={cancel}>Cancel</button>
      <button type="button" className="button crew-settings-primary" onClick={confirm}>Use picture</button>
    </div>
  </div>;
}

/**
 * A bot's avatar as a button that opens a small popover: color, initial, or an uploaded picture
 * framed in a circle. `onChange` gets the new avatar, and the color when the color changed.
 */
export function AvatarPicker({ bot, value, onChange, size = 48 }: {
  bot: Pick<CrewBot, "name" | "color">; value: CrewAvatar; onChange(avatar: CrewAvatar, color?: CrewColor): void; size?: number;
}) {
  const [open, setOpen] = useState(false);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [problem, setProblem] = useState("");
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const popover = useRef<HTMLDivElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const title = useId();
  useEffect(() => () => { if (loaded) URL.revokeObjectURL(loaded.url); }, [loaded]);
  useEffect(() => {
    if (!open) return;
    popover.current?.querySelector<HTMLElement>("input:checked, button")?.focus();
    const away = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) dismiss(false); };
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, [open]);
  function dismiss(refocus = true) {
    setOpen(false); setLoaded(null); setProblem("");
    if (refocus) trigger.current?.focus();
  }
  function choose(avatar: CrewAvatar, color?: CrewColor) { onChange(avatar, color); }
  function picked(chosen: File | undefined) {
    if (!chosen) return;
    setProblem("");
    if (!ACCEPT.split(",").includes(chosen.type)) { setProblem("Choose a PNG, JPEG or WebP picture."); return; }
    const url = URL.createObjectURL(chosen);
    const image = new Image();
    image.onload = () => setLoaded({ image, size: { width: image.naturalWidth, height: image.naturalHeight }, url });
    image.onerror = () => { URL.revokeObjectURL(url); setProblem("Could not read that picture."); };
    image.src = url;
  }
  return <div ref={root} className="crew-avatar-picker" onKeyDown={(event) => {
    if (event.key === "Escape" && open && !event.defaultPrevented) { event.preventDefault(); event.stopPropagation(); dismiss(); }
  }}>
    <button ref={trigger} type="button" className="crew-avatar-trigger" aria-label="Change avatar" aria-haspopup="dialog" aria-expanded={open}
      onClick={() => (open ? dismiss() : setOpen(true))}>
      <BotAvatar bot={{ name: bot.name || "?", color: bot.color, avatar: value }} size={size} />
    </button>
    {open && <div ref={popover} role="dialog" aria-labelledby={title} className="crew-avatar-popover">
      <h3 id={title} className="sr-only">Avatar</h3>
      {loaded ? <Framing loaded={loaded} cancel={() => setLoaded(null)} use={(dataUrl) => { choose({ kind: "image", dataUrl }); dismiss(); }} />
        : <>
          <div role="radiogroup" aria-label="Color" className="crew-avatar-swatches">
            {crewColors.map((color) => <label key={color} aria-label={color}>
              <input type="radio" name={`${title}-color`} value={color} checked={bot.color === color} onChange={() => choose(value, color)} />
              <span className="crew-avatar" data-color={color} aria-hidden="true" />
            </label>)}
          </div>
          <div className="crew-avatar-options">
            <button type="button" className="crew-avatar-option" aria-pressed={value.kind === "initial"} onClick={() => choose({ kind: "initial" })}>
              <BotAvatar bot={{ name: bot.name || "?", color: bot.color }} size={24} />Initial
            </button>
            <button type="button" className="crew-avatar-option" onClick={() => file.current?.click()}>Upload picture</button>
            {value.kind === "image" && <button type="button" className="crew-avatar-option" data-danger="" onClick={() => choose({ kind: "initial" })}>Remove picture</button>}
          </div>
          {problem && <p role="alert" className="crew-settings-error">{problem}</p>}
          <input ref={file} type="file" accept={ACCEPT} hidden aria-hidden="true" tabIndex={-1}
            onChange={(event) => { picked(event.target.files?.[0]); event.target.value = ""; }} />
        </>}
    </div>}
  </div>;
}
