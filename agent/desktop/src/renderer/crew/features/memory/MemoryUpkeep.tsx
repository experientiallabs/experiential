import { useEffect, useState } from "react";
import type { CrewBot } from "../../../../shared.js";
import type { MemoryOverview, UpkeepSettings } from "../../../../main/crew-features/memory.js";
import { useModelName } from "../../../components/ModelPicker.js";
import type { CrewView } from "../../slots/types.js";
import { memoryApi, problemOf, when } from "./api.js";
import { t as translate, useT } from "../../locales/use-locale.js";

type Act = (action: () => Promise<unknown>) => Promise<void>;

function Switch({ label, checked, disabled, change }: { label: string; checked: boolean; disabled?: boolean; change: (on: boolean) => void }) {
  return <label className="flex cursor-pointer items-center justify-between gap-3">
    <span className="text-[13px]">{label}</span>
    <input type="checkbox" role="switch" className="browser-access-switch" checked={checked} disabled={disabled} onChange={(event) => change(event.target.checked)} />
  </label>;
}

/** Memory upkeep for one bot: the switches, Tidy up now and what the last passes did. */
export function UpkeepSection({ bot, data, act }: { bot: CrewBot; data: MemoryOverview; act: Act }) {
  const t = useT();
  const [tidying, setTidying] = useState(false);
  const [upkeep, setUpkeep] = useState(data.upkeep.on);
  const [aboutMe, setAboutMe] = useState(data.upkeep.aboutMe);
  const modelName = useModelName();
  const { noticed, problem, fallback } = data.upkeep;
  return <section aria-label={t("knowledge.memory.upkeep")} className="memory-upkeep">
    <h3>{t("knowledge.memory.upkeep")}</h3>
    <Switch label={t("knowledge.memory.upkeepSwitch")} checked={upkeep && data.enabled} disabled={!data.enabled} change={(on) => { setUpkeep(on); void act(() => memoryApi.setBotOptions(bot.id, { upkeep: on })); }} />
    <p className="memory-meta">{t("knowledge.memory.upkeepDetail")}</p>
    <Switch label={t("knowledge.memory.learnAbout")} checked={aboutMe && upkeep && data.enabled} disabled={!data.enabled || !upkeep} change={(on) => { setAboutMe(on); void act(() => memoryApi.setBotOptions(bot.id, { aboutMe: on })); }} />
    <div className="memory-actions">
      <button type="button" className="button memory-small" disabled={tidying} onClick={() => { setTidying(true); void act(() => memoryApi.tidy(bot.id)).finally(() => setTidying(false)); }}>{t(tidying ? "knowledge.memory.tidying" : "knowledge.memory.tidyNow")}</button>
    </div>
    <p className="memory-meta" role="status">{[data.tidy.at ? t("knowledge.memory.lastTidy", { when: when(data.tidy.at), text: data.tidy.text }) : data.tidy.text,
      noticed ? t("knowledge.memory.lastNoticed", { count: noticed.count, when: when(noticed.at) }) : ""].filter(Boolean).join(" ")}</p>
    {fallback && <p className="memory-meta">{t("knowledge.memory.fallback", { wanted: modelName(fallback.wanted), used: modelName(fallback.used) })}</p>}
    {problem && <p role="alert" className="memory-problem">{problem}</p>}
  </section>;
}

/** Each change to a bot's name, role, instructions or model, with the version before it one click away. */
export function InstructionHistory({ bot, history, act }: { bot: CrewBot; history: MemoryOverview["history"]; act: Act }) {
  const t = useT();
  const [all, setAll] = useState(false);
  const changes = history.filter((row) => row.changed.length);
  if (!changes.length) return null;
  async function restore(at: string) {
    const version = await memoryApi.confirmRestore(bot.id, at);
    if (!version) return;
    try { await window.desktop.crew.saveBot(bot.id, { name: version.name, role: version.role, personality: version.personality, model: version.model, color: bot.color, avatar: bot.avatar }); }
    catch (error) { throw new Error(translate("knowledge.memory.historyFailed", { problem: problemOf(error) })); }
    await memoryApi.snapshot();
  }
  return <section aria-label={t("knowledge.memory.history")}>
    <h3>{t("knowledge.memory.history")}</h3>
    <div className="memory-rows">
      {(all ? changes : changes.slice(0, 4)).map((row) => <div key={row.at} className="memory-change">
        <div className="memory-change-main">
          <p className="memory-change-text">{t("knowledge.memory.historyChanged", { fields: row.changed.join(", ") })}</p>
          <p className="memory-meta">{when(row.at)}</p>
        </div>
        <button type="button" className="memory-link" aria-label={t("knowledge.memory.historyUndo", { when: when(row.at) })} onClick={() => void act(() => restore(row.at))}>{t("knowledge.undo")}</button>
      </div>)}
      {changes.length > 4 && <button type="button" className="memory-link self-start" onClick={() => setAll(!all)}>{all ? t("knowledge.showFewer") : t("knowledge.showAll", { count: changes.length })}</button>}
    </div>
  </section>;
}

/** Settings: the model upkeep uses and whether bots learn from their channels. */
export function MemorySettings({ view }: { view: CrewView }) {
  const t = useT();
  const [settings, setSettings] = useState<UpkeepSettings | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const modelName = useModelName();
  useEffect(() => { void memoryApi.settings().then(setSettings, (error) => setProblem(problemOf(error))); }, []);
  async function change(next: Partial<UpkeepSettings>) {
    setSettings((current) => (current ? { ...current, ...next } : current));
    try { setSettings(await memoryApi.setSettings(next)); } catch (error) { setProblem(problemOf(error)); }
  }
  return <div className="memory-tab memory-settings">
    <section aria-label={t("knowledge.memory.upkeepModel")}>
      <label className="flex items-center justify-between gap-3">
        <span className="text-[13px]">{t("knowledge.memory.upkeepModel")}</span>
        <select className="memory-select" value={settings?.model ?? ""} disabled={!settings} onChange={(event) => void change({ model: event.target.value || null })}>
          <option value="">{t("knowledge.memory.automatic")}</option>
          {view.state.models.map((model) => <option key={model.id} value={model.id}>{modelName(model.id)}</option>)}
        </select>
      </label>
      <p className="memory-meta">{t("knowledge.memory.automaticDetail")}</p>
    </section>
    <section aria-label={t("knowledge.memory.groups")}>
      <Switch label={t("knowledge.memory.groups")} checked={settings?.learnFromGroups === true} disabled={!settings} change={(on) => void change({ learnFromGroups: on })} />
      <p className="memory-meta">{t("knowledge.memory.groupsDetail")}</p>
    </section>
    {problem && <p role="alert" className="memory-problem">{problem}</p>}
  </div>;
}
