import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import type { DesktopOverview, SandboxIsolation } from "../../../main/crew/computer/desktop-api.js";
import { SettingsGroup, SettingsRow } from "../../components/SettingsSections.js";
import { desktopApi, SetupSteps, stateWord, useDesktopOverview } from "../screen/SandboxPanel.js";
import { settingsSections } from "../slots/settings.js";
import type { CrewView } from "../slots/types.js";

const isolations: { value: SandboxIsolation; label: string }[] = [{ value: "per-bot", label: "Per bot" }, { value: "shared", label: "Shared" }];

/** Settings → Private desktops: setup, isolation, the idle stop, and every desktop on this Mac. */
function DesktopSettings({ view }: { view: CrewView }) {
  const { overview, problem, setOverview, building } = useDesktopOverview();
  const [error, setError] = useState("");
  const [minutes, setMinutes] = useState("");
  const [pair, setPair] = useState<[string, string]>(["", ""]);
  const [checking, setChecking] = useState(false);
  useEffect(() => { if (overview) setMinutes(String(overview.settings.idleMinutes)); }, [overview?.settings.idleMinutes]);
  if (!overview) return <p className="text-xs text-muted">{problem || "Loading..."}</p>;
  const update = (work: Promise<DesktopOverview>) => { setError(""); void work.then(setOverview, (failure: Error) => setError(failure.message)); };
  const ready = !!overview.runtime && overview.imageBuilt;
  const perBot = overview.rows.filter((row) => row.managed && row.key !== "shared");
  const running = overview.rows.filter((row) => row.managed && row.state === "running" && row.key && row.key !== "shared");
  const botIdOf = (key: string | null) => view.roster.bots.find((bot) => bot.id === key)?.id ?? "";
  function saveMinutes() {
    const value = Number(minutes);
    if (!Number.isInteger(value) || value < 5 || value > 1440) { setError("Stop idle desktops after 5 to 1,440 minutes."); return; }
    if (value !== overview!.settings.idleMinutes) update(desktopApi.setSettings({ idleMinutes: value }));
  }
  return <>
    <SettingsGroup title="Setup">
      <SettingsRow title={ready ? overview.settings.isolation === "per-bot" ? "Ready for per-bot desktops" : "Ready" : "Not ready"}
        description={overview.runtime ? `${overview.runtime.name} ${overview.runtime.version}` : "Needs Docker or Podman on this Mac."}>
        <button type="button" className="button" disabled={checking} onClick={() => { setChecking(true); update(desktopApi.checkAgain()); setTimeout(() => setChecking(false), 400); }}>Check again</button>
      </SettingsRow>
      {!ready && <div className="pb-3"><SetupSteps overview={overview} building={building} report={setError} /></div>}
      <fieldset className="settings-appearance">
        <legend className="sr-only">Isolation</legend>
        <div className="settings-row-copy" aria-hidden="true">
          <div className="settings-row-title">Isolation</div>
          <p>Per bot gives each bot its own desktop and folder.</p>
        </div>
        <div className="appearance-options">
          {isolations.map(({ value, label }) => <label key={value} className="appearance-choice">
            <input type="radio" name="desktop-isolation" value={value} aria-label={label} checked={overview.settings.isolation === value} onChange={() => update(desktopApi.setSettings({ isolation: value }))} />
            <span>{label}</span>
          </label>)}
        </div>
      </fieldset>
      <SettingsRow title="Stop idle desktops after" description="Never while a bot is working in one.">
        <span className="sandbox-minutes">
          <input type="number" min={5} max={1440} step={5} aria-label="Minutes before an idle desktop stops" value={minutes}
            onChange={(event) => setMinutes(event.target.value)} onBlur={saveMinutes} onKeyDown={(event) => { if (event.key === "Enter") saveMinutes(); }} />
          <span className="text-xs text-muted">minutes</span>
        </span>
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title="Desktops">
      <div className="sandbox-inventory-head">
        <span className="text-xs text-muted">{perBot.length}/{overview.max} created · 4 GB and 2 CPUs each</span>
        <button type="button" className="icon-button" aria-label="Refresh the desktops" title="Refresh" onClick={() => update(desktopApi.overview())}><RefreshCw size={14} /></button>
      </div>
      {overview.rows.length === 0 ? <p className="py-3 text-xs text-muted">Create one from a bot's Screen tab.</p> : <ul className="sandbox-inventory" aria-label="Private desktops on this Mac">
        {overview.rows.map((row) => <li key={row.container} className="sandbox-inventory-row">
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[13px]">{row.owner ?? row.container}</span>
            <span className="block truncate font-mono text-[11px] text-muted">{row.managed ? row.container : "Not made by this app; left alone"}</span>
          </span>
          <span className="text-xs text-muted">{stateWord(row.state, row.inUse)}</span>
          {row.managed && <button type="button" className="button" data-danger disabled={row.inUse} title={row.inUse ? "In use; stop the bot's turn or close the viewer first" : undefined}
            aria-label={`Delete ${row.owner ?? row.container}'s private desktop`} onClick={() => update(desktopApi.removeContainer(row.container))}>Delete</button>}
        </li>)}
      </ul>}
      {running.length >= 2 && <div className="sandbox-two">
        <span className="text-xs">Open two desktops</span>
        {[0, 1].map((index) => <select key={index} className="sandbox-select" aria-label={index === 0 ? "First desktop" : "Second desktop"} value={pair[index]}
          onChange={(event) => setPair((current) => index === 0 ? [event.target.value, current[1]] : [current[0], event.target.value])}>
          <option value="">Choose</option>
          {running.map((row) => <option key={row.container} value={botIdOf(row.key)}>{row.owner}</option>)}
        </select>)}
        <button type="button" className="button" disabled={!pair[0] || !pair[1] || pair[0] === pair[1]} onClick={() => void desktopApi.openTwo(pair[0], pair[1]).catch((failure: Error) => setError(failure.message))}>Open</button>
      </div>}
      <p className="py-3 text-xs text-muted">Files in each bot's folder survive replacing or deleting its desktop; everything else is disposable.</p>
    </SettingsGroup>
    {error && <p role="alert" className="text-xs text-danger">{error}</p>}
  </>;
}

settingsSections.register({ id: "sandbox-desktop", label: "Private desktops", order: 110, render: (view) => <DesktopSettings view={view} /> });
