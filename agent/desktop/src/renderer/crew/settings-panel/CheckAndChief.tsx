import { useId, useRef, useState, type ReactNode } from "react";
import { CHECK_WORK_FIXES, CHECK_WORK_ROUNDS, type CrewCheckWork } from "../../../shared.js";
import { ModelPicker } from "../../components/ModelPicker.js";
import { ChiefBadge } from "../ChiefBadge.js";
import { useCrewView } from "../view.js";
import { Row, SectionError, useSaver } from "./controls.js";
import { AddModel } from "./ModelSection.js";

/** A labelled on/off switch with one line under it. */
function Switch({ label, hint, checked, disabled, onChange, mark }: {
  label: string; hint: string; checked: boolean; disabled?: boolean; onChange(checked: boolean): void; mark?: ReactNode;
}) {
  const id = useId();
  return <div className="crew-settings-switch-row">
    <label htmlFor={id} className="crew-settings-switch-label">{mark}{label}</label>
    <input id={id} type="checkbox" role="switch" className="crew-settings-switch" checked={checked} disabled={disabled}
      aria-describedby={`${id}-hint`} onChange={(event) => onChange(event.target.checked)} />
    <p id={`${id}-hint`}>{hint}</p>
  </div>;
}

/** Check before done: whether another AI checks each finished answer, and who checks it. */
export function CheckSection() {
  const { bot, patch } = useSaver();
  const { roster, state } = useCrewView();
  const id = useId();
  const [choosing, setChoosing] = useState(false);
  const chooseButton = useRef<HTMLButtonElement>(null);
  const check = bot.settings.checkWork;
  const set = (change: Partial<CrewCheckWork>) => void patch("check", { settings: { checkWork: { ...check, ...change } } });
  const others = roster.bots.filter((other) => other.id !== bot.id && other.archivedAt === null);
  // A checker bot that was removed falls back to the bot's own check thread.
  const checker = others.some((other) => other.id === check.checker) ? check.checker : "model";
  const finish = () => { setChoosing(false); requestAnimationFrame(() => chooseButton.current?.focus()); };
  return <>
    <Switch label="Check before done" checked={check.enabled} onChange={(enabled) => set({ enabled })}
      hint={`Another AI checks each finished answer against your request before it counts as done: up to ${CHECK_WORK_ROUNDS} checks and ${CHECK_WORK_FIXES} fixes per answer, each a full turn.`} />
    <Row label="Checked by" htmlFor={`${id}-checker`}>
      <select id={`${id}-checker`} value={checker} onChange={(event) => set({ checker: event.target.value })}>
        <option value="model">Its own check thread on another model</option>
        {others.map((other) => <option key={other.id} value={other.id}>{other.name}</option>)}
      </select>
    </Row>
    {checker === "model" && <Row label="Check model">
      {check.model
        ? <>
          <ModelPicker models={state.models} promotionStatus={state.promotionStatus} value={check.model} disabled={!state.models.length}
            onChange={(model) => set({ model })} />
          <button type="button" className="crew-settings-link" onClick={() => set({ model: null })}>Use the default</button>
        </>
        : <>
          <span className="crew-settings-value">First backup model, else its own</span>
          {choosing
            ? <AddModel models={state.models} promotionStatus={state.promotionStatus} add={(model) => { set({ model }); finish(); }} done={finish} />
            : <button ref={chooseButton} type="button" className="button crew-settings-small" disabled={!state.models.length} onClick={() => setChoosing(true)}>Choose a model</button>}
        </>}
    </Row>}
    <SectionError section="check" />
  </>;
}

/** The Chief of Staff switch, in Permissions. `chiefId` is undefined while the app settings load. */
export function ChiefRow({ chiefId, changed }: { chiefId: string | null | undefined; changed(): Promise<void> }) {
  const { bot, save } = useSaver();
  const { roster } = useCrewView();
  const active = chiefId === bot.id;
  const other = !active && chiefId ? roster.bots.find((entry) => entry.id === chiefId) : undefined;
  const hint = other ? `Replace ${other.name} as Chief of Staff.` : "Coordinates your other bots from its own chat: it can hand them work.";
  return <Switch label="Chief of Staff" hint={hint} checked={active} disabled={chiefId === undefined}
    mark={active ? <span aria-hidden="true"><ChiefBadge size={14} inline /></span> : undefined}
    onChange={(on) => void save("permissions", async () => { await window.desktop.crew.setChief(on ? bot.id : null); await changed(); })} />;
}
