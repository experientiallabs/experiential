import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import type { DesktopOverview, SandboxIsolation } from "../../../main/crew/computer/desktop-api.js";
import { SettingsGroup, SettingsRow } from "../../components/SettingsSections.js";
import { desktopApi, SetupSteps, stateWord, useDesktopOverview } from "../screen/SandboxPanel.js";
import { settingsSections } from "../slots/settings.js";
import { t as translate, useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";

const isolations: { value: SandboxIsolation; label: () => string }[] = [{ value: "per-bot", label: () => translate("voice.desktops.perBot") }, { value: "shared", label: () => translate("voice.desktops.shared") }];

/** Settings → Private desktops: setup, isolation, the idle stop, and every desktop on this Mac. */
function DesktopSettings({ view }: { view: CrewView }) {
  const t = useT();
  const { overview, problem, setOverview, building } = useDesktopOverview();
  const [error, setError] = useState("");
  const [minutes, setMinutes] = useState("");
  const [pair, setPair] = useState<[string, string]>(["", ""]);
  const [checking, setChecking] = useState(false);
  useEffect(() => { if (overview) setMinutes(String(overview.settings.idleMinutes)); }, [overview?.settings.idleMinutes]);
  if (!overview) return <p className="text-xs text-muted">{problem || t("voice.common.loading")}</p>;
  const update = (work: Promise<DesktopOverview>) => { setError(""); void work.then(setOverview, (failure: Error) => setError(failure.message)); };
  const ready = !!overview.runtime && overview.imageBuilt;
  const perBot = overview.rows.filter((row) => row.managed && row.key !== "shared");
  const running = overview.rows.filter((row) => row.managed && row.state === "running" && row.key && row.key !== "shared");
  const botIdOf = (key: string | null) => view.roster.bots.find((bot) => bot.id === key)?.id ?? "";
  function saveMinutes() {
    const value = Number(minutes);
    if (!Number.isInteger(value) || value < 5 || value > 1440) { setError(t("voice.desktops.minutesRange")); return; }
    if (value !== overview!.settings.idleMinutes) update(desktopApi.setSettings({ idleMinutes: value }));
  }
  return <>
    <SettingsGroup title={t("voice.desktops.setup")}>
      <SettingsRow title={ready ? overview.settings.isolation === "per-bot" ? t("voice.desktops.readyPerBot") : t("voice.desktops.ready") : t("voice.desktops.notReady")}
        description={overview.runtime ? `${overview.runtime.name} ${overview.runtime.version}` : t("voice.desktops.needsRuntime")}>
        <button type="button" className="button" disabled={checking} onClick={() => { setChecking(true); update(desktopApi.checkAgain()); setTimeout(() => setChecking(false), 400); }}>{t("voice.desktops.checkAgain")}</button>
      </SettingsRow>
      {!ready && <div className="pb-3"><SetupSteps overview={overview} building={building} report={setError} /></div>}
      <fieldset className="settings-appearance">
        <legend className="sr-only">{t("voice.desktops.isolation")}</legend>
        <div className="settings-row-copy" aria-hidden="true">
          <div className="settings-row-title">{t("voice.desktops.isolation")}</div>
          <p>{t("voice.desktops.isolationHint")}</p>
        </div>
        <div className="appearance-options">
          {isolations.map(({ value, label }) => <label key={value} className="appearance-choice">
            <input type="radio" name="desktop-isolation" value={value} aria-label={label()} checked={overview.settings.isolation === value} onChange={() => update(desktopApi.setSettings({ isolation: value }))} />
            <span>{label()}</span>
          </label>)}
        </div>
      </fieldset>
      <SettingsRow title={t("voice.desktops.idleStop")} description={t("voice.desktops.idleStopHint")}>
        <span className="sandbox-minutes">
          <input type="number" min={5} max={1440} step={5} aria-label={t("voice.desktops.idleMinutes")} value={minutes}
            onChange={(event) => setMinutes(event.target.value)} onBlur={saveMinutes} onKeyDown={(event) => { if (event.key === "Enter") saveMinutes(); }} />
          <span className="text-xs text-muted">{t("voice.desktops.minutes")}</span>
        </span>
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("voice.desktops.desktops")}>
      <div className="sandbox-inventory-head">
        <span className="text-xs text-muted">{t("voice.desktops.created", { created: perBot.length, max: overview.max })}</span>
        <button type="button" className="icon-button" aria-label={t("voice.desktops.refreshAll")} title={t("voice.desktops.refresh")} onClick={() => update(desktopApi.overview())}><RefreshCw size={14} /></button>
      </div>
      {overview.rows.length === 0 ? <p className="py-3 text-xs text-muted">{t("voice.desktops.empty")}</p> : <ul className="sandbox-inventory" aria-label={t("voice.desktops.list")}>
        {overview.rows.map((row) => <li key={row.container} className="sandbox-inventory-row">
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[13px]">{row.owner ?? row.container}</span>
            <span className="block truncate font-mono text-[11px] text-muted">{row.managed ? row.container : t("voice.desktops.notOurs")}</span>
          </span>
          <span className="text-xs text-muted">{stateWord(row.state, row.inUse)}</span>
          {row.managed && <button type="button" className="button" data-danger disabled={row.inUse} title={row.inUse ? t("voice.desktops.inUse") : undefined}
            aria-label={t("voice.desktops.deleteOne", { name: row.owner ?? row.container })} onClick={() => update(desktopApi.removeContainer(row.container))}>{t("voice.common.delete")}</button>}
        </li>)}
      </ul>}
      {running.length >= 2 && <div className="sandbox-two">
        <span className="text-xs">{t("voice.desktops.openTwo")}</span>
        {[0, 1].map((index) => <select key={index} className="sandbox-select" aria-label={index === 0 ? t("voice.desktops.first") : t("voice.desktops.second")} value={pair[index]}
          onChange={(event) => setPair((current) => index === 0 ? [event.target.value, current[1]] : [current[0], event.target.value])}>
          <option value="">{t("voice.desktops.choose")}</option>
          {running.map((row) => <option key={row.container} value={botIdOf(row.key)}>{row.owner}</option>)}
        </select>)}
        <button type="button" className="button" disabled={!pair[0] || !pair[1] || pair[0] === pair[1]} onClick={() => void desktopApi.openTwo(pair[0], pair[1]).catch((failure: Error) => setError(failure.message))}>{t("voice.common.open")}</button>
      </div>}
      <p className="py-3 text-xs text-muted">{t("voice.desktops.filesKept")}</p>
    </SettingsGroup>
    {error && <p role="alert" className="text-xs text-danger">{error}</p>}
  </>;
}

settingsSections.register({ id: "sandbox-desktop", get label() { return translate("voice.desktops.section"); }, order: 110, render: (view) => <DesktopSettings view={view} /> });
