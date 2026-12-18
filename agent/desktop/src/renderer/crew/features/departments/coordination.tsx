import { useEffect, useState } from "react";
import { COORDINATION_MODES, type Coordination, type Department } from "../../../../crew-departments.js";
import type { CrewView } from "../../slots/types.js";
import { Dialog } from "./dialogs.js";
import { api } from "./store.js";

export const COORDINATION_LABELS: Record<Coordination["mode"], { label: string; hint: string }> = {
  none: { label: "Not at all", hint: "Each department works on its own." },
  chiefs: { label: "Only through department chiefs", hint: "Bots work inside their department; Chiefs hand work to other departments." },
  all: { label: "All bots", hint: "Any bot can hand work to a bot in another department." },
  "chief-coordinates": { label: "Chief coordinates", hint: "Bots hand work only to their Chief, who gives it out and checks it." },
};
const key = (pair: readonly string[]) => [...pair].sort().join("|");

/** How departments hand work to each other, and which pairs may. */
export function CoordinationDialog({ view, list }: { view: CrewView; list: Department[] }) {
  const [value, setValue] = useState<Coordination | null>(null);
  useEffect(() => { void api.coordination().then(setValue, (error: Error) => view.report(error.message)); }, [view]);
  const pairs = list.flatMap((a, index) => list.slice(index + 1).map((b) => [a, b] as const));
  const linked = new Set((value?.links ?? []).map(key));
  const toggle = (pair: readonly [Department, Department], on: boolean) => setValue((current) => current && ({
    ...current, links: on ? [...current.links, [pair[0].id, pair[1].id]] : current.links.filter((link) => key(link) !== key([pair[0].id, pair[1].id])),
  }));
  return <Dialog title="Coordination between departments" action="Save" disabled={!value} submit={async () => { if (value) await api.setCoordination(value); }}>
    <p className="text-xs font-normal text-muted">How bots hand work to bots of other departments with the hand-off tool.</p>
    <div className="crew-dept-radios" role="radiogroup" aria-label="Coordination">
      {COORDINATION_MODES.map((mode) => <label key={mode}>
        <input type="radio" name="coordination" checked={value?.mode === mode} disabled={!value} onChange={() => setValue((current) => current && { ...current, mode })} />
        <span><strong>{COORDINATION_LABELS[mode].label}</strong><span>{COORDINATION_LABELS[mode].hint}</span></span>
      </label>)}
    </div>
    {pairs.length > 1 && value && (value.mode === "chiefs" || value.mode === "chief-coordinates") && <div className="crew-field">Linked departments
      <span className="crew-field-hint">None checked: every pair coordinates.</span>
      <div className="crew-members" role="group" aria-label="Linked departments">
        {pairs.map((pair) => <label key={key([pair[0].id, pair[1].id])}>
          <input type="checkbox" checked={linked.has(key([pair[0].id, pair[1].id]))} onChange={(event) => toggle(pair, event.target.checked)} />
          <span className="flex-1">{pair[0].name} ↔ {pair[1].name}</span>
        </label>)}
      </div>
    </div>}
  </Dialog>;
}
