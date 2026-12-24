import { useEffect, useState, type FormEvent, type ReactElement } from "react";
import type { CapabilityChange } from "../../connector-capabilities.js";
import { Plus, RefreshCw } from "lucide-react";
import { localPresets, type LocalPreset } from "../../connector-directory.js";
import type { ConnectorStatus } from "../../shared.js";
import { ConnectorAccounts, SignInWaiting, ToolGrantList, useToolGrants } from "./ConnectorAccounts.js";
import { ConnectorServerForm } from "./ConnectorServerForm.js";
import { keyNames, useConnectorFocus, withScheme } from "./connector-fixes.js";
import { ConnectorMark, hasConnectorMark } from "./Connectors.js";
import { Menu, Switch, useMenu } from "../ui/index.js";
import { readAdvanced } from "./SettingsDialog.js";
import { useT, t } from "../crew/locales/use-locale.js";

/**
 * A line a variant adds under a server's state (Crew: which bots use it). A hook, set once when the
 * variant's modules load, so every row calls it in the same order.
 */
export const serverRowNotes: { use?: (row: ConnectorStatus) => string | null } = {};

/**
 * Crew: a server no bot uses yet asks which bots get it as it turns on (the first bot chosen), in its
 * own row, so turning it on never gives it to every bot and never leaves it with none unsaid.
 * `useNeeded` is a hook, set once like `serverRowNotes`; `Chooser` runs `run` and then grants.
 */
export const serverBots: {
  useNeeded?: (row: ConnectorStatus | undefined) => boolean;
  Chooser?: (props: { row: ConnectorStatus; action: string; run(): Promise<unknown>; close(): void }) => ReactElement;
} = {};

/** A server over this many tools is reached through tool search (main/connector-menu.ts). */
const SEARCH_THRESHOLD = 40;
const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

function where(row: ConnectorStatus): string {
  const server = row.server;
  if (!server) return row.url ?? "";
  if (server.transport === "stdio") return [server.command, ...(server.args ?? [])].join(" ");
  try { return new URL(server.url ?? "").host + (server.transport === "sse" ? " (SSE)" : ""); } catch { return server.url ?? ""; }
}

function state(row: ConnectorStatus): string {
  if (row.pending) return t("classic.settings.servers.state.testing");
  if (row.enabled === false) return row.offReason ? t("classic.settings.servers.state.offFailed") : t("classic.settings.servers.state.off");
  if (row.toolCount === undefined) return t("classic.settings.servers.state.on");
  if (row.toolCount === 0) return t("classic.settings.servers.state.onNoTools");
  // Past the threshold its tools are reached through tool search (main/connector-menu.ts).
  return t(row.toolCount > SEARCH_THRESHOLD ? "classic.settings.servers.state.onToolsSearch" : "classic.settings.servers.state.onTools", { count: row.toolCount });
}

/** The name and description of an "On this computer" preset, in the window's language (`classic.settings.preset.<id>.*`). */
function presetText(preset: LocalPreset, field: "name" | "description"): string {
  return t(`classic.settings.preset.${preset.id}.${field}`);
}

/** Asks only for the refused header or variable values, then tests the server again. */
function FixKeys({ row, close }: { row: ConnectorStatus; close: () => void }) {
  const server = row.server!;
  const names = keyNames(row);
  const [values, setValues] = useState<Record<string, string>>({});
  const [extra, setExtra] = useState({ name: server.transport === "stdio" ? "" : "Authorization", value: "" });
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState("");
  const t = useT();
  async function submit(event: FormEvent) {
    event.preventDefault();
    setWorking(true); setProblem("");
    const savedNames = server.transport === "stdio" ? server.envNames : server.headerNames;
    // Saved names not shown here stay as they are (blank keeps the saved value).
    const rows = Object.fromEntries([...savedNames.map(name => [name, withScheme(name, values[name] ?? "")]), ...(extra.name.trim() && extra.value ? [[extra.name.trim(), withScheme(extra.name.trim(), extra.value)]] : [])]);
    const base = { name: row.name, timeoutMs: server.timeoutMs, resultLimit: server.resultLimit };
    const spec = server.transport === "stdio" ? { ...base, transport: "stdio" as const, command: server.command, args: server.args, env: rows }
      : { ...base, transport: server.transport, url: server.url, headers: rows };
    try { await window.desktop.updateCustomServer(row.id, spec); close(); }
    catch (error) { setProblem(message(error)); }
    finally { setWorking(false); }
  }
  return <form className="custom-connector fix-keys" aria-label={t("classic.settings.servers.fixKeysTitle", { name: row.name })} onSubmit={event => void submit(event)}>
    <h4>{t("classic.settings.servers.fixKeysTitle", { name: row.name })}</h4>
    <p>{t("classic.settings.servers.fixKeysLede")}</p>
    {names.map(name => <label className="server-field" key={name}>{name}
      <input type="password" autoComplete="off" value={values[name] ?? ""} onChange={event => setValues(current => ({ ...current, [name]: event.target.value }))} autoFocus={name === names[0]} />
    </label>)}
    {!names.length && <div className="server-row">
      <input aria-label={t("classic.settings.servers.keyName")} placeholder={t("classic.settings.common.name")} value={extra.name} onChange={event => setExtra({ ...extra, name: event.target.value })} spellCheck={false} />
      <input aria-label={t("classic.settings.servers.keyValue")} type="password" placeholder={t("classic.settings.common.value")} value={extra.value} onChange={event => setExtra({ ...extra, value: event.target.value })} autoFocus />
    </div>}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <div className="custom-connector-actions">
      <button type="button" className="button" onClick={close}>{t("classic.settings.common.cancel")}</button>
      <button type="submit" className="button primary" disabled={working}>{working ? t("classic.settings.common.testing") : t("classic.settings.common.saveAndTest")}</button>
    </div>
  </form>;
}

/** One line per change, in words; names only, never values. */
function capabilityLines(changes: readonly CapabilityChange[]): string[] {
  return changes.flatMap((change): string[] => {
    switch (change.kind) {
      case "command": return [change.before === undefined ? t("classic.settings.servers.changes.runs", { command: change.after })
        : t("classic.settings.servers.changes.nowRuns", { after: change.after, before: change.before })];
      case "url": return [change.before === undefined ? t("classic.settings.servers.changes.connectsTo", { url: change.after })
        : t("classic.settings.servers.changes.nowConnectsTo", { after: change.after, before: change.before })];
      case "env": case "headers": {
        const env = change.kind === "env";
        return [...(change.added.length ? [t(env ? "classic.settings.servers.changes.addedVariables" : "classic.settings.servers.changes.addedHeaders", { names: change.added.join(", ") })] : []),
          ...(change.removed.length ? [t(env ? "classic.settings.servers.changes.removedVariables" : "classic.settings.servers.changes.removedHeaders", { names: change.removed.join(", ") })] : [])];
      }
    }
  });
}

/** What changed since the person last saw the server: its declaration (kept off until turned on) and its tools. */
function ServerChanges({ row }: { row: ConnectorStatus }) {
  const tools = row.toolChanges;
  const t = useT();
  if (!row.capabilityChange?.length && !tools) return null;
  return <div className="server-changes">
    {row.capabilityChange?.length ? <>
      <p className="server-changes-head">{t("classic.settings.servers.changes.declaration")}</p>
      <ul>{capabilityLines(row.capabilityChange).map((line) => <li key={line}>{line}</li>)}</ul>
    </> : null}
    {tools && <>
      <p className="server-changes-head">{t("classic.settings.servers.changes.tools")}</p>
      <ul>
        {tools.added.length > 0 && <li>{t("classic.settings.servers.changes.toolsNew", { names: tools.added.join(", ") })}</li>}
        {tools.changed.length > 0 && <li>{t("classic.settings.servers.changes.toolsChanged", { names: tools.changed.join(", ") })}</li>}
        {tools.removed.length > 0 && <li>{t("classic.settings.servers.changes.toolsGone", { names: tools.removed.join(", ") })}</li>}
      </ul>
    </>}
  </div>;
}

/** One custom server: state, on/off switch, Test, Edit, Remove, keys, sign-in and its always-allowed tools. */
function ServerRow({ row, signedIn }: { row: ConnectorStatus; signedIn: boolean }) {
  const { ref, focus } = useConnectorFocus(row.id);
  const [editing, setEditing] = useState(false);
  // Opened from somewhere that names this server (an import's Connect, a chat): its keys are asked at once.
  const [fixing, setFixing] = useState(() => focus && Boolean(row.missingKeys?.length || row.keysRefused));
  const [confirming, setConfirming] = useState(false);
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState("");
  // A confirmation is a passing line, not page text: it clears itself (toasts sit under the modal sheet).
  const [notice, setNotice] = useState("");
  useEffect(() => { if (!notice) return; const timer = setTimeout(() => setNotice(""), 5000); return () => clearTimeout(timer); }, [notice]);
  const menu = useMenu();
  const [advanced] = useState(readAdvanced);
  const grants = useToolGrants({ provider: row.id });
  const note = serverRowNotes.use?.(row) ?? null;
  const askBots = serverBots.useNeeded?.(row) ?? false;
  const [choosing, setChoosing] = useState(false);
  const on = row.enabled !== false;
  const t = useT();
  async function act(action: () => Promise<unknown>, done?: string) {
    setWorking(true); setProblem(""); setNotice("");
    try { await action(); if (done) setNotice(done); }
    catch (error) { setProblem(message(error)); }
    finally { setWorking(false); }
  }
  if (editing) return <li className="server-item"><ConnectorServerForm editing={row} signedIn={signedIn} close={() => setEditing(false)} /></li>;
  const stdio = row.server?.transport === "stdio";
  const missing = row.missingKeys?.length && !row.pending && !row.offReason ? row.missingKeys : null;
  return <li ref={ref} className="server-item" data-connector={row.id} data-state={row.pending ? "pending" : on ? "on" : "off"}>
    <div className="connector-card-main">
      {hasConnectorMark(row.id) && <ConnectorMark id={row.id} name={row.name} />}
      <div className="connector-copy">
        <strong>{row.name}</strong>
        {/* Where it runs (a host or a command line) is technical detail: Advanced mode shows it (N20). */}
        {advanced && <p className="server-where" title={where(row)}>{where(row)}</p>}
        <p className={"server-state" + (on && !row.pending ? " on" : "")}>{state(row)}</p>
        {note && <p className="server-where" data-server-note>{note}</p>}
        <ServerChanges row={row} />
      </div>
      <div className="server-actions">
        <Switch label={t(on ? "classic.settings.servers.turnOff" : "classic.settings.servers.turnOn", { name: row.name })} checked={on} disabled={!signedIn || working || Boolean(row.pending)}
          onChange={event => event.target.checked && askBots && serverBots.Chooser ? setChoosing(true)
            : void act(() => window.desktop.setConnectorEnabled(row.id, event.target.checked), t(event.target.checked ? "classic.settings.servers.nowOn" : "classic.settings.servers.nowOff", { name: row.name }))} />
        <button type="button" className="button" disabled={!signedIn || working || Boolean(row.pending)} aria-label={t("classic.settings.servers.testNamed", { name: row.name })} onClick={() => void act(() => window.desktop.testConnector(row.id))}>{working ? t("classic.settings.common.testing") : t("classic.settings.common.test")}</button>
        <button type="button" className="button" aria-label={t("classic.settings.servers.moreNamed", { name: row.name })} aria-haspopup="menu" aria-expanded={menu.anchor !== null} onClick={event => menu.toggle(event.currentTarget)}>{t("classic.settings.servers.more")}</button>
        {menu.anchor && <Menu label={t("classic.settings.servers.moreNamed", { name: row.name })} anchor={menu.anchor} close={menu.close} align="end" entries={[
          { id: "edit", label: t("classic.settings.common.editDetails"), run: () => setEditing(true) },
          ...(!stdio ? [{ id: "apps", label: t("classic.settings.common.showApps"), checked: row.showAppsInChat === true,
            run: () => void act(() => window.desktop.setConnectorOptions(row.id, { showAppsInChat: row.showAppsInChat !== true })) },
            { id: "read-only", label: t("classic.settings.common.readOnly"), hint: t("classic.settings.common.readOnlyHint"), checked: row.readOnlyByUser === true,
              run: () => void act(() => window.desktop.setConnectorOptions(row.id, { readOnly: row.readOnlyByUser !== true })) }] : []),
          { kind: "separator" as const, id: "separator" },
          { id: "remove", label: t("classic.settings.common.remove"), danger: true, run: () => setConfirming(true) },
        ]} />}
      </div>
    </div>
    {row.offReason && !row.pending && <div className="connector-note connector-problem" role="alert">
      {row.offReason}{!fixing && row.enabled === false && " " + t("classic.settings.servers.usableOnceOn")}{" "}
      {fixing ? null : row.keysRefused ? <button type="button" className="link-button" onClick={() => setFixing(true)}>{t("classic.settings.servers.fixKeys")}</button>
        : <button type="button" className="link-button" disabled={!signedIn || working} onClick={() => void act(() => window.desktop.testConnector(row.id))}>{t("classic.settings.servers.tryAgain")}</button>}
    </div>}
    {row.problem && <p role="alert" className="connector-note connector-problem">{row.problem}</p>}
    {missing && !fixing && <p className="connector-note server-missing">{t("cred.missingKeys", { names: missing.join(", ") })}
      <button type="button" className="link-button" onClick={() => setFixing(true)}>{t("cred.addKey")}</button></p>}
    <SignInWaiting row={row} />
    {fixing && <FixKeys row={row} close={() => setFixing(false)} />}
    {choosing && serverBots.Chooser && <serverBots.Chooser row={row} action={t("onboard.server.turnOn")} run={() => window.desktop.setConnectorEnabled(row.id, true)} close={() => setChoosing(false)} />}
    {confirming && <div className="server-confirm" role="alertdialog" aria-label={t("classic.settings.common.removeNamed", { name: row.name })}>
      <span>{t("classic.settings.servers.removeConfirm", { name: row.name })}</span>
      <button type="button" className="button" onClick={() => setConfirming(false)}>{t("classic.settings.common.cancel")}</button>
      <button type="button" className="button danger" onClick={() => void act(() => window.desktop.disconnect(row.id)).then(() => setConfirming(false))}>{t("classic.settings.common.remove")}</button>
    </div>}
    {on && row.server?.signsIn && <ConnectorAccounts row={row} signedIn={signedIn} canAdd />}
    <ToolGrantList grants={grants} />
    {notice && <p className="connector-note" role="status">{notice}</p>}
    {problem && <p role="alert" className="connector-note connector-problem">{problem}</p>}
  </li>;
}

/** "Your MCP servers": custom servers, with the add form, presets from "On this computer", and Refresh. */
export function ConnectorServers({ rows, signedIn }: { rows: ConnectorStatus[]; signedIn: boolean }) {
  const [adding, setAdding] = useState<{ preset?: LocalPreset } | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const servers = rows.filter(row => row.custom);
  const t = useT();
  return <section className="connector-group" aria-labelledby="connectors-servers">
    <div className="connector-browse-heading">
      <h4 id="connectors-servers">{t("classic.settings.servers.heading")}</h4>
      <div className="server-heading-actions">
        <button type="button" className="icon-button" aria-label={t("classic.settings.servers.refresh")} disabled={refreshing}
          onClick={() => { setRefreshing(true); void window.desktop.connectors().finally(() => setRefreshing(false)); }}><RefreshCw size={14} /></button>
        {!adding && <button type="button" className="button" disabled={!signedIn} onClick={() => setAdding({})}><Plus size={14} aria-hidden />{t("classic.settings.servers.addCustom")}</button>}
      </div>
    </div>
    {adding && <ConnectorServerForm key={adding.preset?.id ?? "new"} preset={adding.preset} signedIn={signedIn} close={() => setAdding(null)} />}
    {servers.length ? <ul className="connector-list" aria-label={t("classic.settings.servers.heading")}>{servers.map(row => <ServerRow key={row.id} row={row} signedIn={signedIn} />)}</ul>
      : !adding && <p className="settings-empty server-empty"><strong>{t("classic.settings.servers.emptyTitle")}</strong> {t("classic.settings.servers.emptyBody")}</p>}
    <div className="server-presets">
      <h5>{t("classic.settings.servers.onThisComputer")}</h5>
      <ul aria-label={t("classic.settings.servers.onThisComputer")}>
        {localPresets.map(preset => <li key={preset.id}>
          <span className="grant-copy"><strong>{presetText(preset, "name")}</strong><span>{presetText(preset, "description")}</span></span>
          <button type="button" className="button" disabled={!signedIn} aria-label={t("classic.settings.servers.setUpNamed", { name: presetText(preset, "name") })} onClick={() => setAdding({ preset })}>{t("classic.settings.servers.setUp")}</button>
        </li>)}
        <li>
          <span className="grant-copy"><strong>{t("classic.settings.servers.localServerName")}</strong><span>{t("classic.settings.servers.localServerDescription")}</span></span>
          <button type="button" className="button" disabled={!signedIn} onClick={() => setAdding({})}>{t("classic.settings.common.add")}</button>
        </li>
      </ul>
    </div>
  </section>;
}
