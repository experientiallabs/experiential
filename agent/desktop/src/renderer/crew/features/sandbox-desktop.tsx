import { useEffect, useState } from "react";
import { MoreHorizontal, RefreshCw } from "lucide-react";
import { IconButton, Menu, Segmented, Select, useMenu, useToast, type MenuEntry } from "../../ui/index.js";
import type { DesktopOverview, SandboxIsolation } from "../../../main/crew/computer/desktop-api.js";
import { SettingsGroup, SettingsRow } from "../../components/SettingsSections.js";
import { desktopApi, stateWord, useDesktopOverview } from "../screen/SandboxPanel.js";
import { settingsSections } from "../slots/settings.js";
import { t as translate, useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";

/** One desktop on this computer: whose it is and its state; its ids are copied from the menu, never shown. */
function InventoryRow({ row, remove }: { row: DesktopOverview["rows"][number]; remove: () => void }) {
  const t = useT();
  const menu = useMenu();
  const toast = useToast();
  const name = row.owner ?? t("browser.screen.desktop.label");
  const entries: MenuEntry[] = [
    { id: "details", label: t("computer.copyDetails"), run: () => void navigator.clipboard.writeText(row.container).then(() => toast.push(t("computer.copied")), () => {}) },
    ...(row.managed ? [{ id: "delete", label: t("voice.common.delete"), danger: true, disabled: row.inUse, hint: row.inUse ? t("voice.desktops.inUse") : undefined, run: remove }] : []),
  ];
  return <li className="sandbox-inventory-row">
    <span className="min-w-0 flex-1">
      <span className="block truncate text-[13px]">{name}</span>
      {!row.managed && <span className="block truncate text-[12px] text-muted">{t("voice.desktops.notOurs")}</span>}
    </span>
    <span className="text-xs text-muted">{stateWord(row.state, row.inUse)}</span>
    <IconButton label={t("computer.desktop.more", { name })} icon={<MoreHorizontal size={16} />} aria-haspopup="menu" onClick={(event) => menu.toggle(event.currentTarget)} />
    {menu.anchor && <Menu label={name} anchor={menu.anchor} close={menu.close} align="end" entries={entries} />}
  </li>;
}

const isolations: { value: SandboxIsolation; label: () => string }[] = [{ value: "per-bot", label: () => translate("voice.desktops.perBot") }, { value: "shared", label: () => translate("voice.desktops.shared") }];

/** Settings → Private desktops: setup, isolation, the idle stop, and every desktop on this Mac. */
function DesktopSettings({ view }: { view: CrewView }) {
  const t = useT();
  const { overview, problem, setOverview } = useDesktopOverview();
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
        description={overview.runtime ? ready ? t("browser.screen.desktop.runtimeRunning", { runtime: overview.runtime.name === "podman" ? "Podman" : "Docker" }) : t("computer.desktops.setupHint") : t("voice.desktops.needsRuntime")}>
        <button type="button" className="button" disabled={checking} onClick={() => { setChecking(true); update(desktopApi.checkAgain()); setTimeout(() => setChecking(false), 400); }}>{t("voice.desktops.checkAgain")}</button>
      </SettingsRow>
      <SettingsRow title={t("voice.desktops.isolation")} description={t("voice.desktops.isolationHint")}>
        <Segmented label={t("voice.desktops.isolation")} value={overview.settings.isolation} onChange={(value) => update(desktopApi.setSettings({ isolation: value }))}
          options={isolations.map(({ value, label }) => ({ value, label: label() }))} />
      </SettingsRow>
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
        <IconButton label={t("voice.desktops.refreshAll")} title={t("voice.desktops.refresh")} icon={<RefreshCw size={14} />} onClick={() => update(desktopApi.overview())} />
      </div>
      {overview.rows.length === 0 ? <p className="py-3 text-xs text-muted">{t("voice.desktops.empty")}</p> : <ul className="sandbox-inventory" aria-label={t("voice.desktops.list")}>
        {overview.rows.map((row) => <InventoryRow key={row.container} row={row} remove={() => update(desktopApi.removeContainer(row.container))} />)}
      </ul>}
      {running.length >= 2 && <div className="sandbox-two">
        <span className="text-xs">{t("voice.desktops.openTwo")}</span>
        {[0, 1].map((index) => <Select key={index} variant="chip" label={index === 0 ? t("voice.desktops.first") : t("voice.desktops.second")} value={pair[index] || null} placeholder={t("voice.desktops.choose")}
          onChange={(value) => setPair((current) => index === 0 ? [value, current[1]] : [current[0], value])}
          options={running.map((row) => ({ value: botIdOf(row.key), label: row.owner ?? t("browser.screen.desktop.label") }))} />)}
        <button type="button" className="button sm" disabled={!pair[0] || !pair[1] || pair[0] === pair[1]} onClick={() => void desktopApi.openTwo(pair[0], pair[1]).catch((failure: Error) => setError(failure.message))}>{t("voice.common.open")}</button>
      </div>}
      <p className="py-3 text-xs text-muted">{t("voice.desktops.filesKept")}</p>
    </SettingsGroup>
    {error && <p role="alert" className="text-xs text-danger">{error}</p>}
  </>;
}

settingsSections.register({ id: "sandbox-desktop", get label() { return translate("voice.desktops.section"); }, order: 110, render: (view) => <DesktopSettings view={view} /> });
