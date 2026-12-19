import { useId, useRef, useState, type ReactNode } from "react";
import { Select, Switch as UiSwitch } from "../../ui/index.js";
import { CHECK_WORK_FIXES, CHECK_WORK_ROUNDS, type CrewCheckWork } from "../../../shared.js";
import { ModelPicker } from "../../components/ModelPicker.js";
import { ChiefBadge } from "../ChiefBadge.js";
import { useCrewView } from "../view.js";
import { Row, SectionError, useSaver } from "./controls.js";
import { AddModel } from "./ModelSection.js";
import { useT } from "../locales/use-locale.js";

/** A labelled on/off switch (the shared `ui/Switch`) with one short line under it. */
function Switch({ label, hint, long, checked, disabled, onChange, mark }: {
  label: string; hint: string; checked: boolean; disabled?: boolean; onChange(checked: boolean): void; mark?: ReactNode;
  /** A hint longer than one line goes to the label's tooltip (and the switch's description), not under it. */
  long?: boolean;
}) {
  const id = useId();
  return <div className="crew-settings-switch-row">
    <label htmlFor={id} className="crew-settings-switch-label" title={long ? hint : undefined}>{mark}{label}</label>
    <UiSwitch id={id} checked={checked} disabled={disabled} aria-describedby={`${id}-hint`} onChange={(event) => onChange(event.target.checked)} />
    <p id={`${id}-hint`} className={long ? "sr-only" : undefined}>{hint}</p>
  </div>;
}

/** Check before done: whether another AI checks each finished answer, and who checks it. */
export function CheckSection() {
  const t = useT();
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
    <Switch long label={t("shellui.settings.row.checkBeforeDone")} checked={check.enabled} onChange={(enabled) => set({ enabled })}
      hint={t("shellui.check.hint", { rounds: CHECK_WORK_ROUNDS, fixes: CHECK_WORK_FIXES })} />
    <Row label={t("shellui.settings.row.checkedBy")} htmlFor={`${id}-checker`}>
      <Select id={`${id}-checker`} label={t("shellui.settings.row.checkedBy")} value={checker} onChange={(next) => set({ checker: next })}
        options={[{ value: "model", label: t("shellui.check.ownThread") }, ...others.map((other) => ({ value: other.id, label: other.name }))]} />
    </Row>
    {checker === "model" && <Row label={t("shellui.check.model")}>
      {check.model
        ? <>
          <ModelPicker models={state.models} promotionStatus={state.promotionStatus} value={check.model} disabled={!state.models.length}
            onChange={(model) => set({ model })} />
          <button type="button" className="crew-settings-link" onClick={() => set({ model: null })}>{t("shellui.check.useDefault")}</button>
        </>
        : <>
          <span className="crew-settings-value">{t("shellui.check.defaultModel")}</span>
          {choosing
            ? <AddModel models={state.models} promotionStatus={state.promotionStatus} add={(model) => { set({ model }); finish(); }} done={finish} />
            : <button ref={chooseButton} type="button" className="button crew-settings-small" disabled={!state.models.length} onClick={() => setChoosing(true)}>{t("shellui.check.chooseModel")}</button>}
        </>}
    </Row>}
    <SectionError section="check" />
  </>;
}

/** The Chief of Staff switch, in Permissions. `chiefId` is undefined while the app settings load. */
export function ChiefRow({ chiefId, changed }: { chiefId: string | null | undefined; changed(): Promise<void> }) {
  const t = useT();
  const { bot, save } = useSaver();
  const { roster } = useCrewView();
  const active = chiefId === bot.id;
  const other = !active && chiefId ? roster.bots.find((entry) => entry.id === chiefId) : undefined;
  const hint = other ? t("shellui.chief.replace", { name: other.name }) : t("shellui.chief.hint");
  return <Switch label={t("shellui.chief.title")} hint={hint} checked={active} disabled={chiefId === undefined}
    mark={active ? <span aria-hidden="true"><ChiefBadge size={14} inline /></span> : undefined}
    onChange={(on) => void save("permissions", async () => { await window.desktop.crew.setChief(on ? bot.id : null); await changed(); })} />;
}
