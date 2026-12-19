import { useId, useState } from "react";
import type { CrewSettings } from "../../../shared.js";
import { Select, SettingsRow, SettingsSection, Switch } from "../../ui/index.js";
import { settingsSections } from "../slots/settings.js";
import { useCrewShell } from "../shell.js";
import { t as translate, useT } from "../locales/use-locale.js";

/** A choice of minutes from presets; a saved value that is not a preset stays listed. */
function MinutesRow({ label, hint, value, presets, save }: { label: string; hint: string; value: number; presets: readonly number[]; save(minutes: number): Promise<void> }) {
  const t = useT();
  const [problem, setProblem] = useState("");
  const options = [...new Set([...presets, value])].sort((a, b) => a - b).map((minutes) => ({ value: String(minutes), label: t("teams.turns.minutes", { count: minutes }) }));
  return <SettingsRow title={label} description={problem ? <span role="alert" className="text-danger">{problem}</span> : hint}>
    <Select label={label} value={String(value)} options={options} onChange={(next) => { setProblem(""); void save(Number(next)).catch((error: Error) => setProblem(error.message)); }} />
  </SettingsRow>;
}

/** Settings > Crew turns: when group and silent turns stop, and whether idle chats keep the cache warm. */
function TurnSettings() {
  const t = useT();
  const shell = useCrewShell();
  const keepWarmId = useId();
  const settings = shell.crewSettings;
  if (!settings) return <SettingsSection><SettingsRow title={t("teams.turns.loading")} /></SettingsSection>;
  const save = async (change: Partial<Pick<CrewSettings, "groupTurnMinutes" | "stallMinutes" | "keepWarm" | "connectorCallMinutes">>) => {
    await window.desktop.crew.saveCrewSettings(change);
    await shell.refreshSettings();
  };
  return <SettingsSection>
    <MinutesRow label={t("teams.turns.group")} hint={t("teams.turns.groupHint")} presets={[5, 10, 20, 30]} value={settings.groupTurnMinutes} save={(groupTurnMinutes) => save({ groupTurnMinutes })} />
    <MinutesRow label={t("teams.turns.silent")} hint={t("teams.turns.silentHint")} presets={[5, 10, 20, 30, 60, 120]} value={settings.stallMinutes} save={(stallMinutes) => save({ stallMinutes })} />
    <MinutesRow label={t("rosterCross.connectorCall")} hint={t("rosterCross.connectorCallHint")} presets={[1, 2, 5, 10, 30, 60]}
      value={settings.connectorCallMinutes} save={(connectorCallMinutes) => save({ connectorCallMinutes })} />
    <SettingsRow title={t("teams.turns.keepWarm")} controlId={keepWarmId}>
      <Switch id={keepWarmId} checked={settings.keepWarm} onChange={(event) => void save({ keepWarm: event.target.checked })} />
    </SettingsRow>
  </SettingsSection>;
}

settingsSections.register({ id: "turns", order: 10, get label() { return translate("teams.turns.section"); }, render: () => <TurnSettings /> });
