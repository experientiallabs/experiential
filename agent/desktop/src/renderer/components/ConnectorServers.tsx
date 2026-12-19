import { useState, type FormEvent } from "react";
import type { CapabilityChange } from "../../connector-capabilities.js";
import { Plus, RefreshCw } from "lucide-react";
import { localPresets, type LocalPreset } from "../../connector-directory.js";
import type { ConnectorStatus } from "../../shared.js";
import { ConnectorAccounts, SignInWaiting, ToolGrantList, useToolGrants } from "./ConnectorAccounts.js";
import { ConnectorServerForm } from "./ConnectorServerForm.js";
import { ConnectorMark } from "./Connectors.js";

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
  if (row.pending) return "Testing it now.";
  if (row.enabled === false) return row.offReason ? "Saved, but off: the test failed." : "Off";
  const tools = row.toolCount === undefined ? "" : row.toolCount === 0 ? " · Connected, but it offers no tools yet" : ` · ${row.toolCount} ${row.toolCount === 1 ? "tool" : "tools"}`;
  return "On" + tools;
}

/** Asks only for the refused header or variable values, then tests the server again. */
function FixKeys({ row, close }: { row: ConnectorStatus; close: () => void }) {
  const server = row.server!;
  const names = row.keysRefused?.names.length ? row.keysRefused.names : server.transport === "stdio" ? server.envNames : server.headerNames;
  const [values, setValues] = useState<Record<string, string>>({});
  const [extra, setExtra] = useState({ name: server.transport === "stdio" ? "" : "Authorization", value: "" });
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState("");
  async function submit(event: FormEvent) {
    event.preventDefault();
    setWorking(true); setProblem("");
    const savedNames = server.transport === "stdio" ? server.envNames : server.headerNames;
    // Saved names not shown here stay as they are (blank keeps the saved value).
    const rows = Object.fromEntries([...savedNames.map(name => [name, values[name] ?? ""]), ...(extra.name.trim() && extra.value ? [[extra.name.trim(), extra.value]] : [])]);
    const base = { name: row.name, timeoutMs: server.timeoutMs, resultLimit: server.resultLimit };
    const spec = server.transport === "stdio" ? { ...base, transport: "stdio" as const, command: server.command, args: server.args, env: rows }
      : { ...base, transport: server.transport, url: server.url, headers: rows };
    try { await window.desktop.updateCustomServer(row.id, spec); close(); }
    catch (error) { setProblem(message(error)); }
    finally { setWorking(false); }
  }
  return <form className="custom-connector fix-keys" aria-label={`Fix the keys for ${row.name}`} onSubmit={event => void submit(event)}>
    <h4>Fix the keys for {row.name}</h4>
    <p>Paste each value again. The server is tested as soon as you save.</p>
    {names.map(name => <label className="server-field" key={name}>{name}
      <input type="password" autoComplete="off" value={values[name] ?? ""} onChange={event => setValues(current => ({ ...current, [name]: event.target.value }))} autoFocus={name === names[0]} />
    </label>)}
    {!names.length && <div className="server-row">
      <input aria-label="Key name" placeholder="Name" value={extra.name} onChange={event => setExtra({ ...extra, name: event.target.value })} spellCheck={false} />
      <input aria-label="Key value" type="password" placeholder="Value" value={extra.value} onChange={event => setExtra({ ...extra, value: event.target.value })} autoFocus />
    </div>}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <div className="custom-connector-actions">
      <button type="button" className="button" onClick={close}>Cancel</button>
      <button type="submit" className="button primary" disabled={working}>{working ? "Testing..." : "Save and test"}</button>
    </div>
  </form>;
}

/** One line per change, in words; names only, never values. */
function capabilityLines(changes: readonly CapabilityChange[]): string[] {
  return changes.flatMap((change): string[] => {
    switch (change.kind) {
      case "command": return [change.before === undefined ? `Runs: ${change.after}` : `Now runs: ${change.after} (was: ${change.before})`];
      case "url": return [change.before === undefined ? `Connects to: ${change.after}` : `Now connects to: ${change.after} (was: ${change.before})`];
      case "env": case "headers": {
        const noun = change.kind === "env" ? "variables" : "headers";
        return [...(change.added.length ? [`Newly receives ${noun}: ${change.added.join(", ")}`] : []), ...(change.removed.length ? [`No longer receives ${noun}: ${change.removed.join(", ")}`] : [])];
      }
    }
  });
}

/** What changed since the person last saw the server: its declaration (kept off until turned on) and its tools. */
function ServerChanges({ row }: { row: ConnectorStatus }) {
  const tools = row.toolChanges;
  if (!row.capabilityChange?.length && !tools) return null;
  return <div className="server-changes">
    {row.capabilityChange?.length ? <>
      <p className="server-changes-head">Changed. It stays off until you turn it on:</p>
      <ul>{capabilityLines(row.capabilityChange).map((line) => <li key={line}>{line}</li>)}</ul>
    </> : null}
    {tools && <>
      <p className="server-changes-head">Its tools changed at the last connection; permissions saved for changed tools no longer apply:</p>
      <ul>
        {tools.added.length > 0 && <li>New: {tools.added.join(", ")}</li>}
        {tools.changed.length > 0 && <li>Changed: {tools.changed.join(", ")}</li>}
        {tools.removed.length > 0 && <li>Gone: {tools.removed.join(", ")}</li>}
      </ul>
    </>}
  </div>;
}

/** One custom server: state, on/off switch, Test, Edit, Remove, keys, sign-in and its always-allowed tools. */
function ServerRow({ row, signedIn }: { row: ConnectorStatus; signedIn: boolean }) {
  const [editing, setEditing] = useState(false);
  const [fixing, setFixing] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState("");
  const [notice, setNotice] = useState("");
  const grants = useToolGrants({ provider: row.id });
  const on = row.enabled !== false;
  async function act(action: () => Promise<unknown>, done?: string) {
    setWorking(true); setProblem(""); setNotice("");
    try { await action(); if (done) setNotice(done); }
    catch (error) { setProblem(message(error)); }
    finally { setWorking(false); }
  }
  if (editing) return <li className="server-item"><ConnectorServerForm editing={row} signedIn={signedIn} close={() => setEditing(false)} /></li>;
  const stdio = row.server?.transport === "stdio";
  return <li className="server-item" data-connector={row.id} data-state={row.pending ? "pending" : on ? "on" : "off"}>
    <div className="connector-card-main">
      <ConnectorMark id={row.id} name={row.name} />
      <div className="connector-copy">
        <strong>{row.name}</strong>
        <p className="server-where" title={where(row)}>{where(row)}</p>
        <p className={"server-state" + (on && !row.pending ? " on" : "")}>{state(row)}</p>
        <ServerChanges row={row} />
      </div>
      <div className="server-actions">
        <input type="checkbox" role="switch" className="browser-access-switch" aria-label={`Turn ${row.name} ${on ? "off" : "on"}`} checked={on} disabled={!signedIn || working || Boolean(row.pending)}
          onChange={event => void act(() => window.desktop.setConnectorEnabled(row.id, event.target.checked), `${row.name} is now ${event.target.checked ? "on" : "off"}. New chats use this change.`)} />
        <button type="button" className="button" disabled={!signedIn || working || Boolean(row.pending)} aria-label={`Test ${row.name}`} onClick={() => void act(() => window.desktop.testConnector(row.id))}>{working ? "Testing..." : "Test"}</button>
        <details className="connector-manage"><summary className="button" aria-label={`More for ${row.name}`}>More</summary>
          <div className="connector-manage-menu">
            <button type="button" onClick={() => setEditing(true)} aria-label={`Edit ${row.name}`}>Edit details</button>
            {!stdio && <label className="manage-check"><input type="checkbox" checked={row.showAppsInChat === true}
              onChange={event => void act(() => window.desktop.setConnectorOptions(row.id, { showAppsInChat: event.target.checked }))} />Show its apps in chat</label>}
            {!stdio && <label className="manage-check" title="Its calls stop asking each time. Turn on only if none of its tools sends or changes anything; the server's own claim is not enough.">
              <input type="checkbox" checked={row.readOnlyByUser === true} aria-label={`Treat ${row.name} as read-only`}
                onChange={event => void act(() => window.desktop.setConnectorOptions(row.id, { readOnly: event.target.checked }))} />Treat as read-only</label>}
            <button type="button" onClick={() => setConfirming(true)} aria-label={`Remove ${row.name}`}>Remove</button>
          </div>
        </details>
      </div>
    </div>
    {row.offReason && !row.pending && <div className="connector-note connector-problem" role="alert">
      {row.offReason}{row.enabled === false && " Your bots can use it once it's on."}{" "}
      {row.keysRefused ? <button type="button" className="link-button" onClick={() => setFixing(true)}>Fix the keys</button>
        : <button type="button" className="link-button" disabled={!signedIn || working} onClick={() => void act(() => window.desktop.testConnector(row.id))}>Try again</button>}
    </div>}
    {row.problem && <p role="alert" className="connector-note connector-problem">{row.problem}</p>}
    {(row.toolCount ?? 0) > SEARCH_THRESHOLD && on && <p className="connector-note">It offers {row.toolCount} tools, more than some AIs take at once, so its tools are found through tool search.</p>}
    <SignInWaiting row={row} />
    {fixing && <FixKeys row={row} close={() => setFixing(false)} />}
    {confirming && <div className="server-confirm" role="alertdialog" aria-label={`Remove ${row.name}`}>
      <span>Remove the {row.name} server? Its saved keys and sign-in are deleted.</span>
      <button type="button" className="button" onClick={() => setConfirming(false)}>Cancel</button>
      <button type="button" className="button danger" onClick={() => void act(() => window.desktop.disconnect(row.id)).then(() => setConfirming(false))}>Remove</button>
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
  return <section className="connector-group" aria-labelledby="connectors-servers">
    <div className="connector-browse-heading">
      <div>
        <h4 id="connectors-servers">Your MCP servers</h4>
        <p className="settings-lede">Add a server once, as a command on this computer or an address, and every bot you allow can use its tools.</p>
      </div>
      <div className="server-heading-actions">
        <button type="button" className="icon-button" aria-label="Refresh servers" disabled={refreshing}
          onClick={() => { setRefreshing(true); void window.desktop.connectors().finally(() => setRefreshing(false)); }}><RefreshCw size={14} /></button>
        {!adding && <button type="button" className="button" disabled={!signedIn} onClick={() => setAdding({})}><Plus size={14} aria-hidden />Add custom connector</button>}
      </div>
    </div>
    {adding && <ConnectorServerForm key={adding.preset?.id ?? "new"} preset={adding.preset} signedIn={signedIn} close={() => setAdding(null)} />}
    {servers.length ? <ul className="connector-list" aria-label="Your MCP servers">{servers.map(row => <ServerRow key={row.id} row={row} signedIn={signedIn} />)}</ul>
      : !adding && <p className="settings-empty server-empty"><strong>No custom MCP servers yet.</strong> Add a trusted server to give your bots more tools.</p>}
    <div className="server-presets">
      <h5>On this computer</h5>
      <ul aria-label="On this computer">
        {localPresets.map(preset => <li key={preset.id}>
          <span className="grant-copy"><strong>{preset.name}</strong><span>{preset.description}</span></span>
          <button type="button" className="button" disabled={!signedIn} aria-label={`Set up ${preset.name}`} onClick={() => setAdding({ preset })}>Set up</button>
        </li>)}
        <li>
          <span className="grant-copy"><strong>A local server</strong><span>Any MCP server you run with a command.</span></span>
          <button type="button" className="button" disabled={!signedIn} onClick={() => setAdding({})}>Add</button>
        </li>
      </ul>
    </div>
  </section>;
}
