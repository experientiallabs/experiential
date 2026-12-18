import { useState } from "react";
import { IDLE_CHOICES, type BrowserOverview, type BrowserSettings as Settings } from "../../../main/crew/browser/api.js";
import { SettingsGroup, SettingsRow } from "../../components/SettingsSections.js";
import { t, useT } from "../locales/use-locale.js";
import { ManageProfiles } from "./Profiles.js";
import { browserApi, useBrowserOverview } from "./state.js";

function engineLine(overview: BrowserOverview): string {
  const engine = overview.engine;
  switch (engine.state) {
    case "ready": return engine.kind === "chromium" ? t("browser.settings.engineChromium") : t("browser.settings.engineReady");
    case "missing": return t("browser.settings.engineMissing");
    case "installing": return t("browser.installing");
    case "incomplete": return engine.problem;
  }
}

/** Settings → Browser: the built-in browser, idle closing, local sites, a proxy, the language and shared profiles. */
export function BrowserSettings() {
  const t = useT();
  const { overview, problem, set } = useBrowserOverview();
  const [proxy, setProxy] = useState("");
  const [error, setError] = useState("");
  if (!overview) return <p className="text-xs text-muted">{problem || t("browser.loading")}</p>;
  async function change(next: Partial<Settings>) {
    setError("");
    try { set(await browserApi.setSettings(next)); return true; } catch (failure) { setError((failure as Error).message); return false; }
  }
  const { settings } = overview;
  return <>
    <SettingsGroup title={t("browser.settings.group")}>
      <SettingsRow title={t("browser.settings.builtIn")} description={engineLine(overview)}>
        <span className="flex items-center gap-2">
          {(overview.engine.state === "missing" || overview.engine.state === "incomplete") && <button type="button" className="button" onClick={() => void browserApi.install().then(set, (failure: Error) => setError(failure.message))}>{t("browser.install")}</button>}
          <input type="checkbox" role="switch" className="browser-access-switch" aria-label={t("browser.settings.builtIn")} checked={settings.enabled} onChange={(event) => void change({ enabled: event.target.checked })} />
        </span>
      </SettingsRow>
      <SettingsRow title={t("browser.settings.idle")} description={t("browser.settings.idleLine")}>
        <select className="bb-input" aria-label={t("browser.settings.idle")} value={settings.idleMinutes} onChange={(event) => void change({ idleMinutes: Number(event.target.value) })}>
          {IDLE_CHOICES.map((minutes) => <option key={minutes} value={minutes}>{minutes ? t("browser.settings.minutes", { minutes }) : t("browser.settings.never")}</option>)}
        </select>
      </SettingsRow>
      <SettingsRow title={t("browser.settings.local")} description={t("browser.settings.localLine")}>
        <input type="checkbox" role="switch" className="browser-access-switch" aria-label={t("browser.settings.local")} checked={settings.allowLocal} onChange={(event) => void change({ allowLocal: event.target.checked })} />
      </SettingsRow>
      <SettingsRow title={t("browser.settings.native")} description={t("browser.settings.nativeLine")}>
        <input type="checkbox" role="switch" className="browser-access-switch" aria-label={t("browser.settings.native")} checked={settings.nativePages} onChange={(event) => void change({ nativePages: event.target.checked })} />
      </SettingsRow>
      <SettingsRow title={t("browser.settings.proxy")} description={settings.proxy ? t("browser.settings.proxyOn", { proxy: settings.proxy }) : t("browser.settings.proxyLine")}>
        <form className="flex items-center gap-2" onSubmit={(event) => { event.preventDefault(); void change({ proxy }).then((ok) => { if (ok) setProxy(""); }); }}>
          <input className="bb-input" aria-label={t("browser.settings.proxy")} placeholder={settings.proxy ?? "socks5://127.0.0.1:1080"} value={proxy} onChange={(event) => setProxy(event.target.value)} />
          {settings.proxy && !proxy ? <button type="button" className="button" onClick={() => void change({ proxy: null })}>{t("common.remove")}</button>
            : <button type="submit" className="button" disabled={!proxy.trim()}>{t("common.save")}</button>}
        </form>
      </SettingsRow>
      <SettingsRow title={t("browser.settings.language")} description={t("browser.settings.languageLine")}>
        <span className="text-xs text-muted">{overview.language}</span>
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("browser.settings.sharedProfiles")}>
      <div className="py-3"><ManageProfiles overview={overview} report={setError} /></div>
    </SettingsGroup>
    {error && <p role="alert" className="text-xs text-danger">{error}</p>}
  </>;
}
