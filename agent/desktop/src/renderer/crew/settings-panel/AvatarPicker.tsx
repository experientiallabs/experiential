import { useContext, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { crewColors, crewFaces, crewFinishes, crewInks, crewShapes, type CrewAvatar, type CrewBot, type CrewColor } from "../../../shared.js";
import { BotAvatar } from "../Avatar.js";
import { defaultShapeAvatar, type ShapeAvatarValue } from "../avatars/shapes.js";
import type { CrewView } from "../slots/types.js";
import { CrewViewContext } from "../view.js";
import { AvatarCrop } from "../avatars/AvatarCrop.js";
import { AvatarGenerate } from "./AvatarGenerate.js";

const ACCEPT = "image/png,image/jpeg,image/webp";

const label = (word: string) => word.charAt(0).toUpperCase() + word.slice(1);

/** Where the popover sits: under its trigger and inside the window, or centered when the panel is too narrow for it. */
interface Placement { top: number; left: number; centered: boolean }
const NARROW_PANEL = 320;
const MARGIN = 8;

function placeLook(trigger: HTMLElement, popover: HTMLElement): Placement {
  const width = popover.offsetWidth, height = popover.offsetHeight;
  const panel = trigger.closest(".crew-settings");
  if (panel && panel.getBoundingClientRect().width < NARROW_PANEL) {
    return { centered: true, left: Math.max(MARGIN, (innerWidth - width) / 2), top: Math.max(MARGIN, (innerHeight - height) / 2) };
  }
  const rect = trigger.getBoundingClientRect();
  const left = Math.min(Math.max(MARGIN, rect.left), Math.max(MARGIN, innerWidth - width - MARGIN));
  let top = rect.bottom + 6;
  if (top + height > innerHeight - MARGIN) {
    const above = rect.top - 6 - height;
    top = above >= MARGIN ? above : Math.max(MARGIN, innerHeight - height - MARGIN);
  }
  return { centered: false, left, top };
}

function Segmented<T extends string>({ name, legend, options, value, pick }: { name: string; legend: string; options: readonly T[]; value: T | null; pick(option: T): void }) {
  return <div className="crew-look-group">
    <span className="crew-look-label" aria-hidden="true">{legend}</span>
    <div role="radiogroup" aria-label={legend} className="appearance-options">
      {options.map((option) => <label key={option} className="appearance-choice">
        <input type="radio" name={name} value={option} checked={value === option} onChange={() => pick(option)} />
        <span>{label(option)}</span>
      </label>)}
    </div>
  </div>;
}

/** "Use this look for the other bots": an inline confirmation, then one patch per bot keeping each bot's color. */
function ShareLook({ look, others, view }: { look: ShapeAvatarValue; others: CrewBot[]; view: CrewView }) {
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const count = others.length;
  async function apply() {
    setBusy(true); setProblem("");
    const results = await Promise.allSettled(others.map((other) => window.desktop.crew.patchBot(other.id, { avatar: { ...look } })));
    const failed = results.filter((result) => result.status === "rejected").length;
    await view.refresh().catch(() => undefined);
    setBusy(false);
    if (failed) setProblem(`Could not change ${failed === 1 ? "1 bot" : `${failed} bots`}.`);
    else setConfirming(false);
  }
  if (!confirming) {
    return <button type="button" className="crew-avatar-option" onClick={() => setConfirming(true)}>
      Use this look for the other {count === 1 ? "bot" : "bots"} ({count})
    </button>;
  }
  return <div className="crew-look-confirm" role="group" aria-label="Confirm look for other bots">
    <p>Give {count === 1 ? "1 bot" : `${count} bots`} this look?</p>
    <button type="button" className="button" disabled={busy} onClick={() => { setConfirming(false); setProblem(""); }}>Cancel</button>
    <button type="button" className="button crew-settings-primary" disabled={busy} autoFocus onClick={() => void apply()}>{busy ? "Applying..." : "Apply"}</button>
    {problem && <p role="alert" className="crew-settings-error">{problem}</p>}
  </div>;
}

/**
 * A bot's avatar as a button that opens a small popover: color, a shape with a face, the initial,
 * or an uploaded picture, cropped in the window's one cropper (avatars/AvatarCrop.tsx) and drawn in
 * the shape chosen there. `onChange` gets the new avatar, and the color when the
 * color changed. With the bot's `id` (and the Crew view), it can also give the other bots its look.
 */
export function AvatarPicker({ bot, value, onChange, size = 48 }: {
  bot: Pick<CrewBot, "name" | "color"> & Partial<Pick<CrewBot, "id">>; value: CrewAvatar; onChange(avatar: CrewAvatar, color?: CrewColor): void; size?: number;
}) {
  const [open, setOpen] = useState(false);
  const [cropping, setCropping] = useState<File | null>(null);
  const [problem, setProblem] = useState("");
  const [place, setPlace] = useState<Placement | null>(null);
  const view = useContext(CrewViewContext);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const popover = useRef<HTMLDivElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const title = useId();
  const shaped = value.kind === "shape";
  const look: ShapeAvatarValue = shaped ? value : defaultShapeAvatar;
  const others = bot.id && view ? view.roster.bots.filter((other) => other.id !== bot.id && other.archivedAt == null) : [];
  const preview = (avatar: CrewAvatar, previewSize: number) => <BotAvatar bot={{ name: bot.name || "?", color: bot.color, avatar }} size={previewSize} />;
  useEffect(() => {
    if (!open) return;
    popover.current?.querySelector<HTMLElement>("input:checked, button")?.focus();
    const away = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) dismiss(false); };
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, [open]);
  useLayoutEffect(() => {
    if (!open) { setPlace(null); return; }
    const update = () => { if (trigger.current && popover.current) setPlace(placeLook(trigger.current, popover.current)); };
    update();
    const observer = new ResizeObserver(update);
    if (popover.current) observer.observe(popover.current);
    addEventListener("resize", update);
    addEventListener("scroll", update, true);
    return () => { observer.disconnect(); removeEventListener("resize", update); removeEventListener("scroll", update, true); };
  }, [open]);
  function dismiss(refocus = true) {
    setOpen(false); setProblem("");
    if (refocus) trigger.current?.focus();
  }
  function choose(avatar: CrewAvatar, color?: CrewColor) { onChange(avatar, color); }
  function shape(change: Partial<Omit<ShapeAvatarValue, "kind">>) { choose({ ...look, ...change }); }
  function picked(chosen: File | undefined) {
    if (!chosen) return;
    setProblem("");
    if (!ACCEPT.split(",").includes(chosen.type)) { setProblem("Choose a PNG, JPEG or WebP picture."); return; }
    // The cropper takes the popover's place.
    setOpen(false);
    setCropping(chosen);
  }
  return <div ref={root} className="crew-avatar-picker" onKeyDown={(event) => {
    if (event.key === "Escape" && open && !event.defaultPrevented) { event.preventDefault(); event.stopPropagation(); dismiss(); }
  }}>
    <button ref={trigger} type="button" className="crew-avatar-trigger" aria-label="Change avatar" aria-haspopup="dialog" aria-expanded={open}
      onClick={() => (open ? dismiss() : setOpen(true))}>
      <BotAvatar bot={{ name: bot.name || "?", color: bot.color, avatar: value }} size={size} />
    </button>
    {open && place?.centered && <div className="crew-look-scrim" aria-hidden="true" onClick={() => dismiss()} />}
    {open && <div ref={popover} role="dialog" aria-labelledby={title} aria-modal={place?.centered || undefined} className="crew-look"
      data-centered={place?.centered ? "" : undefined}
      style={place ? { top: place.top, left: place.left } : { top: 0, left: 0, visibility: "hidden" }}>
      <h3 id={title} className="sr-only">Avatar</h3>
      <>
          <div className="crew-look-group">
            <span className="crew-look-label" aria-hidden="true">Color</span>
            <div role="radiogroup" aria-label="Color" className="crew-avatar-swatches">
              {crewColors.map((color) => <label key={color} title={label(color)}>
                <input type="radio" name={`${title}-color`} value={color} aria-label={color} checked={bot.color === color} onChange={() => choose(value, color)} />
                <span className="crew-avatar" data-color={color} aria-hidden="true" />
              </label>)}
            </div>
          </div>
          <div className="crew-look-group">
            <span className="crew-look-label" aria-hidden="true">Shape</span>
            <div role="radiogroup" aria-label="Shape" className="crew-look-tiles">
              {crewShapes.map((option) => <label key={option} className="crew-look-tile" title={label(option)}>
                <input type="radio" name={`${title}-shape`} value={option} aria-label={label(option)} checked={shaped && look.shape === option} onChange={() => shape({ shape: option })} />
                {preview({ ...look, shape: option }, 30)}
              </label>)}
            </div>
          </div>
          <div className="crew-look-group">
            <span className="crew-look-label" aria-hidden="true">Face</span>
            <div role="radiogroup" aria-label="Face" className="crew-look-tiles" data-faces="">
              {crewFaces.map((option) => <label key={option} className="crew-look-tile" title={label(option)}>
                <input type="radio" name={`${title}-face`} value={option} aria-label={label(option)} checked={shaped && look.face === option} onChange={() => shape({ face: option })} />
                {preview({ ...look, face: option }, 26)}
              </label>)}
            </div>
          </div>
          <Segmented name={`${title}-ink`} legend="Ink" options={crewInks} value={shaped ? look.ink : null} pick={(ink) => shape({ ink })} />
          <Segmented name={`${title}-finish`} legend="Finish" options={crewFinishes} value={shaped ? look.finish : null} pick={(finish) => shape({ finish })} />
          {bot.id && <AvatarGenerate botId={bot.id} name={bot.name} use={(dataUrl) => { choose({ kind: "image", dataUrl }); dismiss(); }} />}
          <div className="crew-look-footer">
            <div className="crew-avatar-options">
              <button type="button" className="crew-avatar-option" aria-pressed={value.kind === "initial"} onClick={() => choose({ kind: "initial" })}>
                {preview({ kind: "initial" }, 24)}Initial
              </button>
              <button type="button" className="crew-avatar-option" onClick={() => file.current?.click()}>Upload picture</button>
              {value.kind === "image" && <button type="button" className="crew-avatar-option" data-danger="" onClick={() => choose({ kind: "initial" })}>Remove picture</button>}
              {shaped && <button type="button" className="crew-avatar-option" onClick={() => choose({ kind: "initial" })}>Reset</button>}
              {shaped && view && others.length > 0 && <ShareLook look={look} others={others} view={view} />}
            </div>
            {problem && <p role="alert" className="crew-settings-error">{problem}</p>}
          </div>
          <input ref={file} type="file" accept={ACCEPT} hidden aria-hidden="true" tabIndex={-1}
            onChange={(event) => { picked(event.target.files?.[0]); event.target.value = ""; }} />
        </>
    </div>}
    {cropping && <AvatarCrop file={cropping} shape={value.kind === "image" ? value.shape ?? "circle" : "circle"} close={() => { setCropping(null); trigger.current?.focus(); }}
      save={(_png, shape, dataUrl) => { choose(shape === "circle" ? { kind: "image", dataUrl } : { kind: "image", dataUrl, shape }); setCropping(null); trigger.current?.focus(); }} />}
  </div>;
}
