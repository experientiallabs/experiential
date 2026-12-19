import { useEffect, useId, useRef, useState } from "react";
import { ArrowDown, ArrowUp, X } from "lucide-react";
import { MAX_FALLBACK_MODELS, type CrewBotSettings, type CrewEffort, type DesktopModel, type PromotionStatus } from "../../../shared.js";
import { ModelPicker, useModelName } from "../../components/ModelPicker.js";
import { useCrewView } from "../view.js";
import { Row, SectionError, useSaver } from "./controls.js";
import { Segmented, Select } from "../../ui/index.js";
import { t, useT } from "../locales/use-locale.js";

const effortValues = ["auto", "low", "medium", "high"] as const;
type EffortChoice = typeof effortValues[number];
/** The effort choices, labelled in the window's language. */
const efforts = () => effortValues.map((value) => ({ value, label: t(`shellui.effort.${value}`) }));

/** A ModelPicker that opens as soon as it appears and reports when it closes: the "Add backup model" step. */
export function AddModel({ models, promotionStatus, add, done }: { models: DesktopModel[]; promotionStatus: PromotionStatus; add(id: string): void; done(): void }) {
  const box = useRef<HTMLDivElement>(null);
  const finished = useRef(done);
  finished.current = done;
  useEffect(() => {
    const trigger = box.current?.querySelector<HTMLButtonElement>(".model-trigger");
    if (!trigger) return;
    let opened = false;
    const observer = new MutationObserver(() => {
      const expanded = trigger.getAttribute("aria-expanded") === "true";
      if (expanded) opened = true;
      else if (opened) finished.current();
    });
    observer.observe(trigger, { attributes: true, attributeFilter: ["aria-expanded"] });
    trigger.click();
    return () => observer.disconnect();
  }, []);
  return <div ref={box} className="crew-settings-add-model">
    <ModelPicker models={models} promotionStatus={promotionStatus} value={models[0]?.id ?? ""} onChange={add} disabled={false} />
  </div>;
}

function Backups() {
  const t = useT();
  const { bot, patch } = useSaver();
  const { state } = useCrewView();
  const name = useModelName();
  const [adding, setAdding] = useState(false);
  const addButton = useRef<HTMLButtonElement>(null);
  const list = bot.settings.fallbackModels;
  const candidates = state.models.filter((model) => model.id !== bot.model && !list.includes(model.id));
  const save = (next: string[]) => void patch("model", { settings: { fallbackModels: next } });
  const move = (index: number, by: number) => {
    const next = [...list];
    const [item] = next.splice(index, 1);
    next.splice(index + by, 0, item!);
    save(next);
  };
  const finish = () => { setAdding(false); requestAnimationFrame(() => addButton.current?.focus()); };
  return <Row label={t("shellui.settings.row.backupModels")} hint={t("shellui.model.backupHint", { model: name(bot.model) })} stack>
    {list.length > 0 && <ol className="crew-settings-backups" aria-label={t("shellui.settings.row.backupModels")}>
      {list.map((id, index) => <li key={id}>
        <span className="crew-settings-backup-index" aria-hidden="true">{index + 1}</span>
        <span className="min-w-0 flex-1 truncate" title={id}>{name(id)}</span>
        <button type="button" className="icon-button" aria-label={t("shellui.model.moveUp", { name: name(id) })} disabled={index === 0} onClick={() => move(index, -1)}><ArrowUp size={14} /></button>
        <button type="button" className="icon-button" aria-label={t("shellui.model.moveDown", { name: name(id) })} disabled={index === list.length - 1} onClick={() => move(index, 1)}><ArrowDown size={14} /></button>
        <button type="button" className="icon-button" aria-label={t("crew.profile.removeNamed", { name: name(id) })} onClick={() => save(list.filter((entry) => entry !== id))}><X size={14} /></button>
      </li>)}
    </ol>}
    {list.length < MAX_FALLBACK_MODELS && (adding
      ? <AddModel models={candidates} promotionStatus={state.promotionStatus} add={(id) => { save([...list, id]); finish(); }} done={finish} />
      : <button ref={addButton} type="button" className="button crew-settings-small" disabled={!candidates.length} onClick={() => setAdding(true)}>{t("shellui.model.addBackup")}</button>)}
  </Row>;
}

type KeepWarm = CrewBotSettings["keepWarm"];

/** Keep prompt cache warm: the app default (`appDefault`, null while it loads), on or off. */
function KeepWarmRow({ appDefault }: { appDefault: boolean | null }) {
  const t = useT();
  const { bot, patch } = useSaver();
  const id = useId();
  return <Row label={t("shellui.settings.row.keepPromptCacheWarm")} htmlFor={`${id}-warm`}>
    <Select<KeepWarm> id={`${id}-warm`} label={t("shellui.settings.row.keepPromptCacheWarm")} value={bot.settings.keepWarm}
      onChange={(keepWarm) => void patch("model", { settings: { keepWarm } })} options={[
        { value: "default", label: appDefault === null ? t("shellui.model.sameAsSettings") : t("shellui.model.sameAsSettingsValue", { value: appDefault ? t("shellui.common.on") : t("shellui.common.off") }) },
        { value: "on", label: t("shellui.common.on") },
        { value: "off", label: t("shellui.common.off") },
      ]} />
  </Row>;
}

export function ModelSection({ keepWarmDefault }: { keepWarmDefault: boolean | null }) {
  const t = useT();
  const { bot, patch } = useSaver();
  const { state } = useCrewView();
  const effort: EffortChoice = bot.settings.reasoningEffort ?? "auto";
  return <>
    <Row label={t("shellui.settings.row.model")}>
      <ModelPicker models={state.models} promotionStatus={state.promotionStatus} value={bot.model} disabled={!state.models.length}
        onChange={(model) => void patch("model", { model, settings: { fallbackModels: bot.settings.fallbackModels.filter((id) => id !== model) } })} />
    </Row>
    <Row label={t("shellui.settings.row.reasoningEffort")}>
      <Segmented label={t("shellui.settings.row.reasoningEffort")} options={efforts()} value={effort}
        onChange={(choice) => void patch("model", { settings: { reasoningEffort: choice === "auto" ? null : choice as CrewEffort } })} />
    </Row>
    <Backups />
    <KeepWarmRow appDefault={keepWarmDefault} />
    <SectionError section="model" />
  </>;
}
