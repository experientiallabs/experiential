import { openSettings } from "../../../components/SettingsDialog.js";
import { ChevronRight } from "lucide-react";
import type { ToolsConnector } from "../../../../main/crew-features/tools.js";
import { connectorPrefix, type AppAccess, type ToolSettings } from "../../../../crew-tools.js";

const ACCESS: { value: AppAccess; label: string }[] = [{ value: "off", label: "Off" }, { value: "read", label: "Read" }, { value: "write", label: "Read and write" }];

/** One app's tools, from what bots were last offered, each a checkbox; all checked means no list is kept. */
function AppTools({ app, known, granted, disabled, change }: { app: ToolsConnector; known: string[]; granted: string[] | undefined; disabled: boolean; change: (names: string[] | undefined) => void }) {
  if (!known.length) return <p className="tools-status pb-2">Its tools appear here after a message that offers them.</p>;
  const on = new Set(granted ?? known);
  const toggle = (name: string, checked: boolean) => {
    const next = known.filter((entry) => entry === name ? checked : on.has(entry));
    change(next.length === known.length ? undefined : next);
  };
  return <div className="tools-app-tools" aria-label={`${app.name} tools`}>
    <label><input type="checkbox" checked={!granted} disabled={disabled} onChange={(event) => change(event.target.checked ? undefined : [])} />All tools</label>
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
  const limited = settings.limitApps === true;
  // Only apps this computer is signed in to; the directory's others are connected in Settings first.
  const apps = connectors.filter((app) => app.connected);
  const setAccess = (id: string, access: AppAccess) => void save({ ...settings, apps: { ...settings.apps, [id]: access } });
  const setTools = (id: string, names: string[] | undefined) => {
    const appTools = { ...settings.appTools };
    if (names === undefined) delete appTools[id]; else appTools[id] = names;
    void save({ ...settings, appTools: Object.keys(appTools).length ? appTools : undefined });
  };
  return <section aria-label="Connected apps" className="flex flex-col">
    <h3>Connected apps</h3>
    <div className="tools-list">
      <label className="tools-row">
        <span className="tools-row-copy"><strong>Limit to specific apps</strong><span>{limited ? "Each app gets only the access you choose." : `${name} may use every app this chat has turned on.`}</span></span>
        <input type="checkbox" role="switch" className="browser-access-switch flex-none" aria-label="Limit to specific apps" checked={limited} disabled={disabled}
          onChange={(event) => void save({ ...settings, limitApps: event.target.checked || undefined })} />
      </label>
      {apps.map((app) => {
        const prefix = connectorPrefix(app.id);
        const known = Object.keys(sizes).filter((tool) => tool.startsWith(prefix)).sort();
        return <div key={app.id}>
          <div className="tools-row">
            <span className="tools-row-copy"><strong>{app.name}</strong></span>
            {limited && <select className="tools-field" aria-label={`${app.name} access`} disabled={disabled} value={settings.apps?.[app.id] ?? "write"} onChange={(event) => setAccess(app.id, event.target.value as AppAccess)}>
              {ACCESS.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
            </select>}
          </div>
          <details className="tools-disclosure">
            <summary><ChevronRight size={13} />Tools{settings.appTools?.[app.id] && <span className="tools-status ml-auto font-normal">{settings.appTools[app.id]!.length} chosen</span>}</summary>
            <AppTools app={app} known={known} granted={settings.appTools?.[app.id]} disabled={disabled} change={(names) => setTools(app.id, names)} />
          </details>
        </div>;
      })}
      {!apps.length && <p className="tools-status py-2">No apps yet. <button type="button" className="underline" onClick={() => openSettings("connectors")}>Connect an app…</button></p>}
    </div>
  </section>;
}
