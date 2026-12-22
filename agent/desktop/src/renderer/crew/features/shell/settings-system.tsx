import { useEffect, useId, useState } from "react";
import type { ShellSettings } from "../../../../main/crew-features/shell/index.js";
import { Button, SettingsRow, SettingsSection as SettingsGroup } from "../../../ui/index.js";
import { LANGUAGES, localeFor, type LanguagePreference } from "../../locales/index.js";
import { useT } from "../../locales/use-locale.js";
import { problemOf, shell, useShellStatus } from "./api.js";
import { SettingsLoading } from "../../../components/SettingsLoading.js";
import { Select, SwitchRow } from "./controls.js";

/** What your bots call you: a row among General's first ones. */
export function NameSettings() {
  const t = useT();
  const { status, failed, reload } = useShellStatus();
  const [problem, setProblem] = useState("");
  const [name, setName] = useState<string | null>(null);
  const nameId = useId();
  useEffect(() => { if (status && name === null) setName(status.settings.userName); }, [status, name]);
  if (!status) return <SettingsLoading failed={failed} retry={reload} />;
  return <SettingsGroup>
    <SettingsRow title={t("system.name")} description={problem ? <span role="alert" className="text-danger">{problem}</span> : t("system.nameHint")} controlId={nameId}>
      <form className="crew-shell-name" onSubmit={(event) => { event.preventDefault(); void shell.change({ userName: name ?? "" }).catch((error) => setProblem(problemOf(error))); }}>
        {(name ?? "") !== status.settings.userName && <Button type="submit">{t("common.save")}</Button>}
        <input id={nameId} className="crew-shell-input" value={name ?? ""} maxLength={60} placeholder={status.onboarding.suggestedName} onChange={(event) => setName(event.target.value)} />
      </form>
    </SettingsRow>
  </SettingsGroup>;
}

/** Startup, the menu bar item and keep-awake. */
export function SystemSettings() {
  const t = useT();
  const { status, failed, reload } = useShellStatus();
  const [problem, setProblem] = useState("");
  if (!status) return <SettingsLoading failed={failed} retry={reload} />;
  const { startup, power } = status.settings;
  const change = (value: Partial<ShellSettings>) => void shell.change(value).catch((error) => setProblem(problemOf(error)));
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsGroup title={t("system.startup")}>
      <SwitchRow title={t("system.openAtLogin")} description={status.loginSupported ? t("system.openAtLoginHint") : t("system.openAtLoginUnavailable")}
        checked={startup.openAtLogin} disabled={!status.loginSupported} onChange={(openAtLogin) => change({ startup: { ...startup, openAtLogin } })} />
      <SwitchRow title={t("system.tray")} description={t("system.trayHint")} checked={startup.tray} onChange={(tray) => change({ startup: { ...startup, tray, closeToTray: tray && startup.closeToTray } })} />
      <SwitchRow title={t("system.closeToTray")} description={t("system.closeToTrayHint")} checked={startup.closeToTray} disabled={!startup.tray} onChange={(closeToTray) => change({ startup: { ...startup, closeToTray } })} />
    </SettingsGroup>
    <SettingsGroup title={t("system.power")}>
      <SwitchRow title={t("system.keepAwake")} description={status.keepingAwake ? t("system.keepingAwake") : t("system.keepAwakeHint")} checked={power.keepAwake} onChange={(keepAwake) => change({ power: { ...power, keepAwake } })} />
      <SwitchRow title={t("system.onBattery")} checked={power.onBattery} disabled={!power.keepAwake} onChange={(onBattery) => change({ power: { ...power, onBattery } })} />
    </SettingsGroup>
  </>;
}

/** Pause every bot: one switch on the Chat page, beside the other rules for how bots work. */
export function PauseSettings() {
  const t = useT();
  const { status, failed, reload } = useShellStatus();
  const [problem, setProblem] = useState("");
  if (!status) return <SettingsLoading failed={failed} retry={reload} />;
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsGroup>
      <SwitchRow title={t("system.pauseAll")} description={t("system.pauseAllHint")} checked={status.settings.pausedAll} onChange={(paused) => void shell.setPausedAll(paused).catch((error) => setProblem(problemOf(error)))} />
    </SettingsGroup>
  </>;
}

export function LanguageSettings() {
  const t = useT();
  const { status, failed, reload } = useShellStatus();
  const [problem, setProblem] = useState("");
  const languageId = useId();
  if (!status) return <SettingsLoading failed={failed} retry={reload} />;
  const system = LANGUAGES.find((language) => language.code === localeFor(status.systemLocale))?.name ?? "English";
  const options: Array<{ value: LanguagePreference; label: string }> = [{ value: "system", label: t("language.system", { language: system }) }, ...LANGUAGES.map((language) => ({ value: language.code, label: language.name }))];
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsGroup>
      <SettingsRow title={t("language.title")} description={t("language.hint")} controlId={languageId}>
        <Select id={languageId} label={t("language.title")} value={status.settings.language} options={options} onChange={(language) => void shell.change({ language }).catch((error) => setProblem(problemOf(error)))} />
      </SettingsRow>
    </SettingsGroup>
  </>;
}
