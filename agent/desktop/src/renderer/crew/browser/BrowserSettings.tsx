import { useState } from "react";
import { IDLE_CHOICES, type BrowserOverview, type BrowserSettings as Settings } from "../../../main/crew/browser/api.js";
import { SettingsGroup, SettingsRow } from "../../components/SettingsSections.js";
import { ManageProfiles } from "./Profiles.js";
import { browserApi, useBrowserOverview } from "./state.js";

function engineLine(overview: BrowserOverview): string {
  const engine = overview.engine;
  switch (engine.state) {
    case "ready": return engine.kind === "chromium" ? "Ready. Bots use a basic browser because Google Chrome isn't installed; many sites block it. Install Google Chrome and restart the app." : "Ready. Bots get a browser you can watch and take over.";
    case "missing": return "Not installed yet. Installs the first time you open a bot's browser.";
    case "installing": return "Installing...";
    case "incomplete": return engine.problem;
  }
}

/** Settings → Browser: the built-in browser, idle closing, local sites, a proxy, the language and shared profiles. */
export function BrowserSettings() {
  const { overview, problem, set } = useBrowserOverview();
  const [proxy, setProxy] = useState("");
  const [error, setError] = useState("");
  if (!overview) return <p className="text-xs text-muted">{problem || "Loading..."}</p>;
  async function change(next: Partial<Settings>) {
    setError("");
    try { set(await browserApi.setSettings(next)); return true; } catch (failure) { setError((failure as Error).message); return false; }
  }
  const { settings } = overview;
  return <>
    <SettingsGroup title="Bot browsers">
      <SettingsRow title="Built-in browser" description={engineLine(overview)}>
        <span className="flex items-center gap-2">
          {(overview.engine.state === "missing" || overview.engine.state === "incomplete") && <button type="button" className="button" onClick={() => void browserApi.install().then(set, (failure: Error) => setError(failure.message))}>Install</button>}
          <input type="checkbox" role="switch" className="browser-access-switch" aria-label="Built-in browser" checked={settings.enabled} onChange={(event) => void change({ enabled: event.target.checked })} />
        </span>
      </SettingsRow>
      <SettingsRow title="Close unused browsers after" description="A bot's browser closes after it sits unused this long. Never keeps it open until the app quits.">
        <select className="bb-input" aria-label="Close unused browsers after" value={settings.idleMinutes} onChange={(event) => void change({ idleMinutes: Number(event.target.value) })}>
          {IDLE_CHOICES.map((minutes) => <option key={minutes} value={minutes}>{minutes ? `${minutes} min` : "Never"}</option>)}
        </select>
      </SettingsRow>
      <SettingsRow title="Open local sites" description="Lets bot browsers open sites on this computer and your local network. The app's own ports stay blocked.">
        <input type="checkbox" role="switch" className="browser-access-switch" aria-label="Open local sites" checked={settings.allowLocal} onChange={(event) => void change({ allowLocal: event.target.checked })} />
      </SettingsRow>
      <SettingsRow title="Show pages natively" description="The Browser tab shows the bot's page itself instead of a live picture. Links you follow open in the bot's browser.">
        <input type="checkbox" role="switch" className="browser-access-switch" aria-label="Show pages natively" checked={settings.nativePages} onChange={(event) => void change({ nativePages: event.target.checked })} />
      </SettingsRow>
      <SettingsRow title="SOCKS5 proxy" description={settings.proxy ? `Public sites go through ${settings.proxy}.` : "Optional, without a password, for public sites in the built-in browser."}>
        <form className="flex items-center gap-2" onSubmit={(event) => { event.preventDefault(); void change({ proxy }).then((ok) => { if (ok) setProxy(""); }); }}>
          <input className="bb-input" aria-label="SOCKS5 proxy" placeholder={settings.proxy ?? "socks5://127.0.0.1:1080"} value={proxy} onChange={(event) => setProxy(event.target.value)} />
          {settings.proxy && !proxy ? <button type="button" className="button" onClick={() => void change({ proxy: null })}>Remove</button>
            : <button type="submit" className="button" disabled={!proxy.trim()}>Save</button>}
        </form>
      </SettingsRow>
      <SettingsRow title="Language" description="Bot browsers use the system language for pages and sites.">
        <span className="text-xs text-muted">{overview.language}</span>
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title="Shared profiles">
      <div className="py-3"><ManageProfiles overview={overview} report={setError} /></div>
    </SettingsGroup>
    {error && <p role="alert" className="text-xs text-danger">{error}</p>}
  </>;
}
