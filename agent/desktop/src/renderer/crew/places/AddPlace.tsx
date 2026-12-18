import { useEffect, useRef, useState, type FormEvent } from "react";
import { X } from "lucide-react";
import type { CrewColor, CrewPlace } from "../../../shared.js";
import { useCrewPlace } from "./context.js";
import { nameClash, problemText } from "./model.js";
import { PlaceColors } from "./PlaceMenu.js";
import { PlaceMark } from "./PlaceMark.js";
import { useT } from "../locales/use-locale.js";

/**
 * "Add a folder on this computer": choose a folder, then name and color it. The host lists the
 * folder as soon as it is chosen; Cancel takes a newly listed folder off the list again.
 */
export function AddPlace({ close, added }: { close: () => void; added: (place: CrewPlace) => void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const { places, refresh } = useCrewPlace();
  const [chosen, setChosen] = useState<{ place: CrewPlace; fresh: boolean } | null>(null);
  const [name, setName] = useState("");
  const [color, setColor] = useState<CrewColor | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const done = useRef(false);
  useEffect(() => { dialog.current?.showModal(); }, []);

  async function choose() {
    setProblem(""); setBusy(true);
    try {
      const known = new Set(places.places.map((place) => place.id));
      const place = await window.desktop.crew.addPlace();
      if (!place) return;
      if (chosen?.fresh && chosen.place.id !== place.id) await window.desktop.crew.removePlace(chosen.place.id);
      known.delete(chosen?.fresh ? chosen.place.id : "");
      setChosen({ place, fresh: !known.has(place.id) });
      setName(place.name); setColor(place.color);
      refresh();
    } catch (error) { setProblem(problemText(error)); }
    finally { setBusy(false); }
  }
  async function create(event: FormEvent) {
    event.preventDefault();
    if (!chosen) return;
    const clean = name.trim();
    if (!clean) { setProblem(t("shellui.places.nameRequired")); return; }
    const clash = nameClash(places.places, clean, chosen.place.id);
    if (clash) { setProblem(clash); return; }
    setBusy(true); setProblem("");
    try {
      const place = clean === chosen.place.name && color === chosen.place.color ? chosen.place
        : await window.desktop.crew.savePlace(chosen.place.id, { name: clean, color });
      done.current = true;
      refresh(); added(place); dialog.current?.close();
    } catch (error) { setProblem(problemText(error)); }
    finally { setBusy(false); }
  }
  function closed() {
    if (chosen?.fresh && !done.current) void window.desktop.crew.removePlace(chosen.place.id).finally(refresh);
    close();
  }

  return <dialog ref={dialog} className="crew-dialog crew-place-add" aria-label={t("shellui.places.addTitle")} onClose={closed}>
    <form onSubmit={(event) => void create(event)}>
      <header><h2>{t("shellui.places.addTitle")}</h2>
        <button type="button" className="icon-button ms-auto" aria-label={t("crew.editor.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      <div className="crew-fields">
        {!chosen ? <div className="crew-field">{t("crew.profile.folder")}
          <span className="crew-field-hint">{t("shellui.places.folderHint")}</span>
          <div><button type="button" className="button" autoFocus disabled={busy} onClick={() => void choose()}>{t("shellui.places.chooseFolder")}</button></div>
        </div> : <>
          <div className="crew-place-preview">
            <PlaceMark place={{ kind: "project", name: name.trim() || chosen.place.name, color }} size={40} />
            <div className="min-w-0"><strong>{name.trim() || chosen.place.name}</strong><span title={chosen.place.path ?? undefined}>{chosen.place.path}</span></div>
            <button type="button" className="button ms-auto" disabled={busy} onClick={() => void choose()}>{t("shellui.places.change")}</button>
          </div>
          <label className="crew-field">{t("shellui.settings.row.name")}
            <input value={name} maxLength={80} required autoFocus onFocus={(event) => event.currentTarget.select()} onChange={(event) => { setName(event.target.value); setProblem(""); }} />
          </label>
          <fieldset className="crew-field"><legend className="mb-1.5">{t("shellui.settings.row.color")}</legend>
            <PlaceColors name="new-place-color" value={color} onChange={setColor} />
          </fieldset>
        </>}
        {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      </div>
      <footer>
        <button type="button" className="button" onClick={() => dialog.current?.close()}>{t("common.cancel")}</button>
        <button type="submit" className="button primary" disabled={!chosen || busy}>{t("shellui.places.create")}</button>
      </footer>
    </form>
  </dialog>;
}
