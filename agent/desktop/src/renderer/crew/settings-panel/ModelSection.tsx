import { useEffect, useId, useRef, useState } from "react";
import { ArrowDown, ArrowUp, X } from "lucide-react";
import { MAX_FALLBACK_MODELS, type CrewBotSettings, type CrewEffort, type DesktopModel, type PromotionStatus } from "../../../shared.js";
import { ModelPicker, useModelName } from "../../components/ModelPicker.js";
import { useCrewView } from "../view.js";
import { Row, SectionError, useSaver } from "./controls.js";
import { Segmented, Select } from "../../ui/index.js";
import { effortsFor } from "../../../model-efforts.js";
import { t, useT } from "../locales/use-locale.js";

type EffortChoice = "auto" | CrewEffort;
/** An effort's name in the window's language. */
export function effortLabel(value: EffortChoice): string {
  return ["auto", "low", "medium", "high"].includes(value) ? t(`shellui.effort.${value}`) : t(`chatActions.effort.${value}`);
}
/** Auto and the efforts the model offers, labelled in the window's language. */
export const effortChoices = (model: DesktopModel | undefined) => (["auto", ...effortsFor(model)] as EffortChoice[]).map((value) => ({ value, label: effortLabel(value) }));

const CHAT_MODEL = "crew-model:";
/** The bot's threads (its main conversation too) that use a model of their own, chosen in the message box. */
function ownModelThreads(conversationIds: readonly string[], model: string): string[] {
  try { return conversationIds.filter((id) => { const own = localStorage.getItem(`${CHAT_MODEL}${id}`); return !!own && own !== model; }); } catch { return []; }
}

/** "N threads use their own model." with Switch them too, which makes them follow the bot's model again. */
function ThreadModels({ conversationIds, model }: { conversationIds: string[]; model: string }) {
  const t = useT();
  const [, redraw] = useState(0);
  const own = ownModelThreads(conversationIds, model);
  if (!own.length) return null;
  return <p className="crew-settings-note" role="status">
    {t("chatActions.threadModels", { count: own.length })}{" "}
    <button type="button" className="crew-card-link" onClick={() => {
      try { for (const id of own) localStorage.removeItem(`${CHAT_MODEL}${id}`); } catch { /* Nothing kept to clear. */ }
      window.dispatchEvent(new Event("crew-chat-models"));
      redraw((count) => count + 1);
    }}>{t("chatActions.switchThreads")}</button>
  </p>;
}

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
  const model = state.models.find((entry) => entry.id === bot.model);
  const choices = effortChoices(model);
  // A saved effort the model does not take runs as Auto, and shows so.
  const effort: EffortChoice = choices.some((choice) => choice.value === bot.settings.reasoningEffort) ? bot.settings.reasoningEffort! : "auto";
  const chooseEffort = (choice: EffortChoice) => void patch("model", { settings: { reasoningEffort: choice === "auto" ? null : choice } });
  return <>
    <Row label={t("shellui.settings.row.model")}>
      <ModelPicker models={state.models} promotionStatus={state.promotionStatus} value={bot.model} disabled={!state.models.length}
        onChange={(model) => void patch("model", { model, settings: { fallbackModels: bot.settings.fallbackModels.filter((id) => id !== model) } })} />
    </Row>
    <ThreadModels conversationIds={[bot.conversationId, ...bot.threads]} model={bot.model} />
    <Row label={t("shellui.settings.row.reasoningEffort")}>
      {choices.length <= 4 ? <Segmented label={t("shellui.settings.row.reasoningEffort")} options={choices} value={effort} onChange={chooseEffort} />
        : <Select label={t("shellui.settings.row.reasoningEffort")} value={effort} options={choices} onChange={(value) => chooseEffort(value as EffortChoice)} />}
    </Row>
    <Backups />
    <KeepWarmRow appDefault={keepWarmDefault} />
    <SectionError section="model" />
  </>;
}
