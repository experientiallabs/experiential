import { useEffect, useState } from "react";
import type { ShellSettings } from "../../../../main/crew-features/shell/index.js";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { LANGUAGES, localeFor, type LanguagePreference } from "../../locales/index.js";
import { useT } from "../../locales/use-locale.js";
import { problemOf, shell, useShellStatus } from "./api.js";
import { Select, SwitchRow } from "./controls.js";

/** Startup, the menu bar item, keep-awake, pausing every bot and the person's name. */
export function SystemSettings() {
  const t = useT();
  const { status } = useShellStatus();
  const [problem, setProblem] = useState("");
  const [name, setName] = useState<string | null>(null);
  useEffect(() => { if (status && name === null) setName(status.settings.userName); }, [status, name]);
  if (!status) return null;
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
    <SettingsGroup title={t("system.bots")}>
      <SwitchRow title={t("system.pauseAll")} description={t("system.pauseAllHint")} checked={status.settings.pausedAll} onChange={(paused) => void shell.setPausedAll(paused).catch((error) => setProblem(problemOf(error)))} />
      <SettingsRow title={t("system.name")} description={t("system.nameHint")}>
        <form className="crew-cap" onSubmit={(event) => { event.preventDefault(); change({ userName: name ?? "" }); }}>
          <input aria-label={t("system.name")} value={name ?? ""} maxLength={60} placeholder={status.onboarding.suggestedName} onChange={(event) => setName(event.target.value)} />
          {(name ?? "") !== status.settings.userName && <button type="submit" className="button">{t("common.save")}</button>}
        </form>
      </SettingsRow>
    </SettingsGroup>
  </>;
}

export function LanguageSettings() {
  const t = useT();
  const { status } = useShellStatus();
  const [problem, setProblem] = useState("");
  if (!status) return null;
  const system = LANGUAGES.find((language) => language.code === localeFor(status.systemLocale))?.name ?? "English";
  const options: Array<{ value: LanguagePreference; label: string }> = [{ value: "system", label: t("language.system", { language: system }) }, ...LANGUAGES.map((language) => ({ value: language.code, label: language.name }))];
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsGroup>
      <SettingsRow title={t("language.title")} description={t("language.hint")}>
        <Select label={t("language.title")} value={status.settings.language} options={options} onChange={(language) => void shell.change({ language }).catch((error) => setProblem(problemOf(error)))} />
      </SettingsRow>
    </SettingsGroup>
  </>;
}
