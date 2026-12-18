import { openSettings } from "../../../components/SettingsDialog.js";
import { ChevronRight } from "lucide-react";
import type { ToolsConnector } from "../../../../main/crew-features/tools.js";
import { connectorPrefix, type AppAccess, type ToolSettings } from "../../../../crew-tools.js";
import { useT } from "../../locales/use-locale.js";

const ACCESS: readonly AppAccess[] = ["off", "read", "write"];

/** One app's tools, from what bots were last offered, each a checkbox; all checked means no list is kept. */
function AppTools({ app, known, granted, disabled, change }: { app: ToolsConnector; known: string[]; granted: string[] | undefined; disabled: boolean; change: (names: string[] | undefined) => void }) {
  const t = useT();
  if (!known.length) return <p className="tools-status pb-2">{t("shellui.tools.appToolsLater")}</p>;
  const on = new Set(granted ?? known);
  const toggle = (name: string, checked: boolean) => {
    const next = known.filter((entry) => entry === name ? checked : on.has(entry));
    change(next.length === known.length ? undefined : next);
  };
  return <div className="tools-app-tools" aria-label={t("shellui.tools.appTools", { name: app.name })}>
    <label><input type="checkbox" checked={!granted} disabled={disabled} onChange={(event) => change(event.target.checked ? undefined : [])} />{t("shellui.tools.allTools")}</label>
    {known.map((name) => <label key={name} title={name}><input type="checkbox" checked={on.has(name)} disabled={disabled} onChange={(event) => toggle(name, event.target.checked)} /><span>{name}</span></label>)}
  </div>;
}

/**
 * Connected apps: limit the bot to some apps, each Off, Read or Read and write, and pick the tools
 * of each app it may call. The Connected apps group switch above turns them all off.
 */
export function AppsAccess({ name, settings, connectors, sizes, disabled, save }: {
  name: string; settings: ToolSettings; connectors: ToolsConnector[]; sizes: Record<string, number>;
  disabled: boolean; save: (next: ToolSettings) => Promise<boolean>;
}) {
  const t = useT();
  const limited = settings.limitApps === true;
  // Only apps this computer is signed in to; the directory's others are connected in Settings first.
  const apps = connectors.filter((app) => app.connected);
  const setAccess = (id: string, access: AppAccess) => void save({ ...settings, apps: { ...settings.apps, [id]: access } });
  const setTools = (id: string, names: string[] | undefined) => {
    const appTools = { ...settings.appTools };
    if (names === undefined) delete appTools[id]; else appTools[id] = names;
    void save({ ...settings, appTools: Object.keys(appTools).length ? appTools : undefined });
  };
  return <section aria-label={t("shellui.tools.group.apps")} className="flex flex-col">
    <h3>{t("shellui.tools.group.apps")}</h3>
    <div className="tools-list">
      <label className="tools-row">
        <span className="tools-row-copy"><strong>{t("shellui.tools.limitApps")}</strong><span>{limited ? t("shellui.tools.limitAppsOn") : t("shellui.tools.limitAppsOff", { name })}</span></span>
        <input type="checkbox" role="switch" className="browser-access-switch flex-none" aria-label={t("shellui.tools.limitApps")} checked={limited} disabled={disabled}
          onChange={(event) => void save({ ...settings, limitApps: event.target.checked || undefined })} />
      </label>
      {apps.map((app) => {
        const prefix = connectorPrefix(app.id);
        const known = Object.keys(sizes).filter((tool) => tool.startsWith(prefix)).sort();
        return <div key={app.id}>
          <div className="tools-row">
            <span className="tools-row-copy"><strong>{app.name}</strong></span>
            {limited && <select className="tools-field" aria-label={t("shellui.tools.appAccess", { name: app.name })} disabled={disabled} value={settings.apps?.[app.id] ?? "write"} onChange={(event) => setAccess(app.id, event.target.value as AppAccess)}>
              {ACCESS.map((option) => <option key={option} value={option}>{t(`shellui.tools.access.${option}`)}</option>)}
            </select>}
          </div>
          <details className="tools-disclosure">
            <summary><ChevronRight size={13} />{t("shellui.tools.title")}{settings.appTools?.[app.id] && <span className="tools-status ml-auto font-normal">{t("shellui.tools.chosen", { count: settings.appTools[app.id]!.length })}</span>}</summary>
            <AppTools app={app} known={known} granted={settings.appTools?.[app.id]} disabled={disabled} change={(names) => setTools(app.id, names)} />
          </details>
        </div>;
      })}
      {!apps.length && <p className="tools-status py-2">{t("shellui.tools.noApps")} <button type="button" className="underline" onClick={() => openSettings("connectors")}>{t("shellui.tools.connectApp")}</button></p>}
    </div>
  </section>;
}
