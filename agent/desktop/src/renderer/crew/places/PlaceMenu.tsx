import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { crewColors, type CrewColor, type CrewPlace } from "../../../shared.js";
import { useCrewPlace } from "./context.js";
import { isMissing, nameClash, problemText } from "./model.js";
import { PlaceMark } from "./PlaceMark.js";
import { useT } from "../locales/use-locale.js";

/** Where a sheet opens: beside a tile (its rect) or at a point. Kept inside the window. */
export type SheetAnchor = { x: number; y: number };

/** A small sheet beside its opener. Escape or a click elsewhere closes it and focus returns. */
export function Sheet({ label, at, width = 288, close, children }: { label: string; at: SheetAnchor; width?: number; close: () => void; children: ReactNode }) {
  const sheet = useRef<HTMLDivElement>(null);
  const [top, setTop] = useState(at.y);
  const closing = useRef(close);
  closing.current = close;
  useEffect(() => {
    const opener = document.activeElement;
    sheet.current?.querySelector<HTMLElement>("input, button")?.focus();
    const height = sheet.current?.offsetHeight ?? 0;
    setTop(Math.max(8, Math.min(at.y, window.innerHeight - height - 8)));
    const away = (event: MouseEvent) => { if (!sheet.current?.contains(event.target as Node)) closing.current(); };
    window.addEventListener("mousedown", away);
    return () => {
      window.removeEventListener("mousedown", away);
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus();
    };
  }, [at.y]);
  function keys(event: KeyboardEvent) {
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close(); }
  }
  return <div ref={sheet} role="dialog" aria-label={label} className="crew-place-sheet" onKeyDown={keys}
    style={{ left: Math.max(8, Math.min(at.x, window.innerWidth - width - 8)), top, width }}>{children}</div>;
}

/** Color radios: every crew color and none. Saves on choice. */
export function PlaceColors({ value, onChange, name }: { value: CrewColor | null; onChange(color: CrewColor | null): void; name: string }) {
  const t = useT();
  const label = (color: CrewColor | null) => color ? t(`shellui.look.color.${color}`) : t("shellui.places.noColor");
  return <div role="radiogroup" aria-label={t("shellui.settings.row.color")} className="crew-place-colors">
    {[null, ...crewColors].map((color) => <label key={color ?? "none"} title={label(color)}>
      <input type="radio" name={name} aria-label={label(color)} checked={value === color} onChange={() => onChange(color)} />
      <span className="crew-place-swatch" data-color={color ?? undefined} />
    </label>)}
  </div>;
}

function RenameRow({ place, done }: { place: CrewPlace; done: () => void }) {
  const t = useT();
  const { places, refresh } = useCrewPlace();
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(place.name);
  const [problem, setProblem] = useState("");
  async function save() {
    const clean = name.trim();
    if (!clean || clean === place.name) { setEditing(false); return; }
    const clash = nameClash(places.places, clean, place.id);
    if (clash) { setProblem(clash); return; }
    try { await window.desktop.crew.savePlace(place.id, { name: clean }); refresh(); setEditing(false); done(); }
    catch (error) { setProblem(problemText(error) || t("shellui.places.failed")); }
  }
  if (!editing) return <button type="button" className="crew-place-item" onClick={() => setEditing(true)}>{t("shellui.threads.rename")}</button>;
  return <div className="crew-place-rename">
    <input aria-label={t("shellui.places.nameLabel")} value={name} maxLength={80} autoFocus onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => { setName(event.target.value); setProblem(""); }}
      onKeyDown={(event) => {
        if (event.key === "Enter") { event.preventDefault(); void save(); }
        else if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setEditing(false); setName(place.name); setProblem(""); }
      }} />
    <div className="crew-place-actions">
      <button type="button" className="button" onClick={() => { setEditing(false); setName(place.name); setProblem(""); }}>{t("common.cancel")}</button>
      <button type="button" className="button" onClick={() => void save()}>{t("common.save")}</button>
    </div>
    {problem && <p role="alert" className="crew-place-problem">{problem}</p>}
  </div>;
}

function RemoveRow({ place, done }: { place: CrewPlace; done: () => void }) {
  const t = useT();
  const { refresh } = useCrewPlace();
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  async function remove() {
    setBusy(true); setProblem("");
    try {
      if (!await window.desktop.crew.removePlace(place.id)) throw new Error(t("shellui.places.failed"));
      refresh(); done();
    } catch (error) { setProblem(problemText(error)); }
    finally { setBusy(false); }
  }
  if (!asking) return <button type="button" className="crew-place-item" data-danger="" onClick={() => setAsking(true)}>{t("shellui.places.removeFromList")}</button>;
  return <div className="crew-place-confirm">
    <p>{t("shellui.places.removeConfirm", { name: place.name })}</p>
    <div className="crew-place-actions">
      <button type="button" className="button" onClick={() => setAsking(false)} autoFocus>{t("common.cancel")}</button>
      <button type="button" className="button" data-danger="" disabled={busy} onClick={() => void remove()}>{t("common.remove")}</button>
    </div>
    {problem && <p role="alert" className="crew-place-problem">{problem}</p>}
  </div>;
}

/** A place's menu: rename, color, show bots together, remove (not the private place). */
export function PlaceMenu({ place, at, close }: { place: CrewPlace; at: SheetAnchor; close: () => void }) {
  const t = useT();
  const { places, refresh } = useCrewPlace();
  const [problem, setProblem] = useState("");
  const [saving, setSaving] = useState(false);
  async function color(next: CrewColor | null) {
    try { await window.desktop.crew.savePlace(place.id, { color: next }); refresh(); close(); }
    catch { setProblem(t("shellui.places.colorFailed")); }
  }
  async function together(on: boolean) {
    setSaving(true); setProblem("");
    try { await window.desktop.crew.setPlacesTogether(on); refresh(); }
    catch { setProblem(t("shellui.places.saveFailed")); }
    finally { setSaving(false); }
  }
  return <Sheet label={t("shellui.places.sheetLabel", { name: place.name })} at={at} close={close}>
    <header className="crew-place-sheet-head">
      <PlaceMark place={{ ...place, missing: isMissing(place) }} size={28} />
      <div className="min-w-0">
        <strong>{place.name}</strong>
        <span title={place.path ?? undefined}>{isMissing(place) ? t("shellui.places.missing") : place.path ?? t("shellui.places.ownFolder")}</span>
      </div>
    </header>
    <RenameRow place={place} done={() => {}} />
    <div className="crew-place-group"><span>{t("shellui.settings.row.color")}</span><PlaceColors name={`place-color-${place.id}`} value={place.color} onChange={(next) => void color(next)} /></div>
    <label className="crew-place-item crew-place-check">
      <input type="checkbox" checked={places.together} disabled={saving} onChange={(event) => void together(event.target.checked)} />
      {t("shellui.places.together")}
    </label>
    {problem && <p role="alert" className="crew-place-problem">{problem}</p>}
    {place.kind === "project" && <><hr /><RemoveRow place={place} done={close} /></>}
  </Sheet>;
}
