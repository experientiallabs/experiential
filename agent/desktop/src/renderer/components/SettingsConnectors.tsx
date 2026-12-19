import { useId, useState } from "react";
import { Check, Search } from "lucide-react";
import { connectorCategories, type ConnectorCategory } from "../../connector-directory.js";
import type { ConnectorStatus } from "../../shared.js";
import { ConnectorAccounts, SignInWaiting, ToolGrantList, useToolGrants } from "./ConnectorAccounts.js";
import { ConnectorServers } from "./ConnectorServers.js";
import { ConnectorMark } from "./Connectors.js";

const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

function ConnectorCard({ row, signedIn, connected: listed }: { row: ConnectorStatus; signedIn: boolean; connected?: boolean }) {
  const [setup, setSetup] = useState(false);
  const [clientId, setClientId] = useState("");
  const [problem, setProblem] = useState("");
  const [working, setWorking] = useState(false);
  const fieldId = useId();
  const grants = useToolGrants({ provider: row.id });
  async function act(action: () => Promise<unknown>) {
    setWorking(true); setProblem("");
    try { await action(); setSetup(false); }
    catch (error) { setProblem(message(error)); }
    finally { setWorking(false); }
  }
  function connect() {
    if (!row.configured && !setup) { setSetup(true); return; }
    void act(() => window.desktop.connect(row.id, setup ? clientId.trim() : undefined));
  }
  const connected = Boolean(row.label) || Boolean(row.accounts?.length);
  const signedOut = connected && !row.label;
  return <li className="connector-card" data-connector={row.id} data-state={row.pending ? "pending" : connected ? "connected" : "available"}>
    <div className="connector-card-main">
      <ConnectorMark id={row.id} name={row.name} />
      <div className="connector-copy">
        <strong>{row.name}</strong>
        <p>{row.description}</p>
        {row.label && !listed && <small className="connector-account"><Check size={12} aria-hidden />{row.label}</small>}
        {row.kind === "slack" && row.configured && !connected && !row.pending && signedIn && !setup &&
          <details className="connector-options"><summary>Advanced</summary>
            <button type="button" disabled={working} onClick={() => { setProblem(""); setSetup(true); }}>Use a different Slack client ID</button>
          </details>}
      </div>
      <div className="connector-actions">
        {row.pending ? <button type="button" className="button" onClick={() => void window.desktop.cancelConnect(row.id).catch((e: Error) => setProblem(message(e)))}>Cancel</button> :
          connected || row.problem ? <details className="connector-manage"><summary className="button" aria-label={"Manage " + row.name}>Manage</summary>
            <div className="connector-manage-menu">
              <button type="button" disabled={working || !signedIn || signedOut} onClick={() => void act(() => window.desktop.testConnector(row.id))}>Test</button>
              <button type="button" disabled={working || !signedIn} onClick={connect}>Reconnect</button>
              {row.kind === "remote" && connected && <label className="manage-check"><input type="checkbox" checked={row.showAppsInChat === true}
                onChange={event => void act(() => window.desktop.setConnectorOptions(row.id, { showAppsInChat: event.target.checked }))} />Show its apps in chat</label>}
              {row.kind === "remote" && connected && <label className="manage-check" title="Its calls stop asking each time. Turn on only if none of its tools sends or changes anything; the server's own claim is not enough.">
                <input type="checkbox" checked={row.readOnlyByUser === true} aria-label={`Treat ${row.name} as read-only`}
                  onChange={event => void act(() => window.desktop.setConnectorOptions(row.id, { readOnly: event.target.checked }))} />Treat as read-only</label>}
              <button type="button" disabled={working} onClick={() => void act(() => window.desktop.disconnect(row.id))}>Disconnect</button>
            </div></details> :
          <button className="button" type="button" disabled={!signedIn || working || setup} aria-label={"Connect " + row.name} onClick={connect}>Connect</button>}
      </div>
    </div>
    <SignInWaiting row={row} />
    {setup && !row.pending && !connected && <form className="connector-setup" onSubmit={event => { event.preventDefault(); connect(); }}>
      <label htmlFor={fieldId}>{row.name} app client ID</label>
      <input id={fieldId} autoFocus required value={clientId} onChange={event => setClientId(event.target.value)} autoComplete="off" spellCheck={false} />
      <div><button className="button" type="button" onClick={() => { setClientId(""); setSetup(false); }}>Cancel</button><button className="button primary" type="submit" disabled={!signedIn || !clientId.trim() || working}>Continue in browser</button></div>
    </form>}
    {listed && <ConnectorAccounts row={row} signedIn={signedIn} canAdd={connected && !row.pending} />}
    {listed && (row.toolCount ?? 0) > 40 && <p className="connector-note">It offers {row.toolCount} tools, more than some AIs take at once, so its tools are found through tool search.</p>}
    {listed && <ToolGrantList grants={grants} />}
    {(problem || row.problem) && <p role="alert" className="connector-note connector-problem">{problem || row.problem}</p>}
  </li>;
}

const categoryOf = (row: ConnectorStatus): ConnectorCategory =>
  row.kind === "github" ? "development" : row.kind === "slack" ? "productivity" : (row.category as ConnectorCategory | undefined) ?? "productivity";

export function ConnectorSettings({ rows, signedIn, problem }: { rows: ConnectorStatus[]; signedIn: boolean; problem: string }) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<ConnectorCategory | "all">("all");
  const needle = query.trim().toLowerCase();
  const matches = (row: ConnectorStatus) => !needle || [row.name, row.description, row.url ?? ""].some(text => text.toLowerCase().includes(needle));
  const directory = rows.filter(row => !row.custom);
  const active = directory.filter(row => row.label || row.accounts?.length || row.pending || row.problem);
  const available = directory.filter(row => !active.includes(row) && matches(row) && (category === "all" || categoryOf(row) === category));
  return <section className="connector-panel" aria-label="Available connectors">
    <p className="settings-lede">{signedIn ? "New chats can use connected apps. Each chat asks before a tool's first use." : "Sign in to exp-code to connect your accounts."}</p>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    {active.length > 0 && <section className="connector-group" aria-labelledby="connectors-connected">
      <h4 id="connectors-connected">Connected</h4>
      <ul className="connector-list" aria-label="Connected connectors">{active.map(row => <ConnectorCard key={row.id} row={row} signedIn={signedIn} connected />)}</ul>
    </section>}
    <ConnectorServers rows={rows} signedIn={signedIn} />
    <section className="connector-group" aria-labelledby="connectors-browse">
      <div className="connector-browse-heading">
        <h4 id="connectors-browse">Browse connectors</h4>
      </div>
      <div className="connector-filters">
        <label className="connector-search"><Search size={14} aria-hidden /><input type="search" aria-label="Search connectors" placeholder="Search connectors" value={query} onChange={event => setQuery(event.target.value)} /></label>
        <div className="connector-categories" role="group" aria-label="Filter by category">
          {(["all", ...Object.keys(connectorCategories)] as const).map(key => <button key={key} type="button" aria-pressed={category === key}
            onClick={() => setCategory(key as ConnectorCategory | "all")}>{key === "all" ? "All" : connectorCategories[key as ConnectorCategory]}</button>)}
        </div>
      </div>
      {available.length ? <ul className="connector-grid" aria-label="Connectors">{available.map(row => <ConnectorCard key={row.id} row={row} signedIn={signedIn} />)}</ul>
        : <p className="settings-empty" role="status">{needle ? `No connectors match “${query.trim()}”. You can add any MCP server under Your MCP servers.` : "Every connector in this category is connected."}</p>}
    </section>
  </section>;
}
