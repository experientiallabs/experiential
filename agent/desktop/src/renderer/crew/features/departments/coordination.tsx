import { useEffect, useState } from "react";
import { COORDINATION_MODES, type Coordination, type Department } from "../../../../crew-departments.js";
import type { CrewView } from "../../slots/types.js";
import { Dialog } from "./dialogs.js";
import { useT } from "../../locales/use-locale.js";
import { api } from "./store.js";

/** The locale keys of each mode's label and hint. */
export const COORDINATION_LABELS: Record<Coordination["mode"], { label: string; hint: string }> = {
  none: { label: "teams.coord.none", hint: "teams.coord.noneHint" },
  chiefs: { label: "teams.coord.chiefs", hint: "teams.coord.chiefsHint" },
  all: { label: "teams.coord.all", hint: "teams.coord.allHint" },
  "chief-coordinates": { label: "teams.coord.chiefCoordinates", hint: "teams.coord.chiefCoordinatesHint" },
};
const key = (pair: readonly string[]) => [...pair].sort().join("|");

/** How departments hand work to each other, and which pairs may. */
export function CoordinationDialog({ view, list }: { view: CrewView; list: Department[] }) {
  const t = useT();
  const [value, setValue] = useState<Coordination | null>(null);
  useEffect(() => { void api.coordination().then(setValue, (error: Error) => view.report(error.message)); }, [view]);
  const pairs = list.flatMap((a, index) => list.slice(index + 1).map((b) => [a, b] as const));
  const linked = new Set((value?.links ?? []).map(key));
  const toggle = (pair: readonly [Department, Department], on: boolean) => setValue((current) => current && ({
    ...current, links: on ? [...current.links, [pair[0].id, pair[1].id]] : current.links.filter((link) => key(link) !== key([pair[0].id, pair[1].id])),
  }));
  return <Dialog title={t("teams.coord.title")} action={t("common.save")} disabled={!value} submit={async () => { if (value) await api.setCoordination(value); }}>
    <p className="text-xs font-normal text-muted">{t("teams.coord.intro")}</p>
    <div className="crew-dept-radios" role="radiogroup" aria-label={t("teams.map.coordination")}>
      {COORDINATION_MODES.map((mode) => <label key={mode}>
        <input type="radio" name="coordination" checked={value?.mode === mode} disabled={!value} onChange={() => setValue((current) => current && { ...current, mode })} />
        <span><strong>{t(COORDINATION_LABELS[mode].label)}</strong><span>{t(COORDINATION_LABELS[mode].hint)}</span></span>
      </label>)}
    </div>
    {pairs.length > 1 && value && (value.mode === "chiefs" || value.mode === "chief-coordinates") && <div className="crew-field">{t("teams.coord.linked")}
      <span className="crew-field-hint">{t("teams.coord.linkedHint")}</span>
      <div className="crew-members" role="group" aria-label={t("teams.coord.linked")}>
        {pairs.map((pair) => <label key={key([pair[0].id, pair[1].id])}>
          <input type="checkbox" checked={linked.has(key([pair[0].id, pair[1].id]))} onChange={(event) => toggle(pair, event.target.checked)} />
          <span className="flex-1">{pair[0].name} ↔ {pair[1].name}</span>
        </label>)}
      </div>
    </div>}
  </Dialog>;
}
