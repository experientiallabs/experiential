import { useId, useState } from "react";
import { Check, Search } from "lucide-react";
import { connectorCategories, type ConnectorCategory } from "../../connector-directory.js";
import type { ConnectorStatus } from "../../shared.js";
import { ConnectorAccounts, SignInWaiting, ToolGrantList, useToolGrants } from "./ConnectorAccounts.js";
import { ConnectorServers } from "./ConnectorServers.js";
import { ConnectorMark } from "./Connectors.js";
import { Menu, useMenu } from "../ui/index.js";
import { fill, useSheetText } from "./settings-text.js";

const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

function ConnectorCard({ row, signedIn, connected: listed }: { row: ConnectorStatus; signedIn: boolean; connected?: boolean }) {
  const [setup, setSetup] = useState(false);
  const [clientId, setClientId] = useState("");
  const [problem, setProblem] = useState("");
  const [working, setWorking] = useState(false);
  const fieldId = useId();
  const grants = useToolGrants({ provider: row.id });
  const menu = useMenu();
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
          connected || row.problem ? <>
            <button type="button" className="button" aria-label={"Manage " + row.name} aria-haspopup="menu" aria-expanded={menu.anchor !== null} onClick={event => menu.toggle(event.currentTarget)}>Manage</button>
            {menu.anchor && <Menu label={"Manage " + row.name} anchor={menu.anchor} close={menu.close} align="end" entries={[
              { id: "test", label: "Test", disabled: working || !signedIn || signedOut, run: () => void act(() => window.desktop.testConnector(row.id)) },
              { id: "reconnect", label: "Reconnect", disabled: working || !signedIn, run: connect },
              ...(row.kind === "remote" && connected ? [{ id: "apps", label: "Show its apps in chat", checked: row.showAppsInChat === true,
                run: () => void act(() => window.desktop.setConnectorOptions(row.id, { showAppsInChat: row.showAppsInChat !== true })) },
            { id: "read-only", label: "Treat as read-only", hint: "Its calls stop asking each time. Turn on only if none of its tools sends or changes anything; the server's own claim is not enough.", checked: row.readOnlyByUser === true,
              run: () => void act(() => window.desktop.setConnectorOptions(row.id, { readOnly: row.readOnlyByUser !== true })) }] : []),
              { kind: "separator" as const, id: "separator" },
              { id: "disconnect", label: "Disconnect", danger: true, disabled: working, run: () => void act(() => window.desktop.disconnect(row.id)) },
            ]} />}
          </> :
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
  const text = useSheetText();
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<ConnectorCategory | "all">("all");
  const needle = query.trim().toLowerCase();
  const matches = (row: ConnectorStatus) => !needle || [row.name, row.description, row.url ?? ""].some(text => text.toLowerCase().includes(needle));
  const directory = rows.filter(row => !row.custom);
  const active = directory.filter(row => row.label || row.accounts?.length || row.pending || row.problem);
  const available = directory.filter(row => !active.includes(row) && matches(row) && (category === "all" || categoryOf(row) === category));
  return <section className="connector-panel" aria-label="Available connectors">
    {!signedIn && <p className="settings-lede">{text.connectorsSignIn}</p>}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    {active.length > 0 && <section className="connector-group" aria-labelledby="connectors-connected">
      <h4 id="connectors-connected">{text.connectorsConnected}</h4>
      <ul className="connector-list" aria-label="Connected connectors">{active.map(row => <ConnectorCard key={row.id} row={row} signedIn={signedIn} connected />)}</ul>
    </section>}
    {/* Search first: the directory is a plain list under its search; your own servers come after it. */}
    <section className="connector-group" aria-labelledby="connectors-browse">
      <div className="connector-browse-heading">
        <h4 id="connectors-browse">{text.browseConnectors}</h4>
      </div>
      <div className="connector-filters">
        <label className="connector-search"><Search size={14} aria-hidden /><input type="search" aria-label={text.searchConnectors} placeholder={text.searchConnectors} value={query} onChange={event => setQuery(event.target.value)} /></label>
        <div className="connector-categories" role="group" aria-label={text.filterCategory}>
          {(["all", ...Object.keys(connectorCategories)] as const).map(key => <button key={key} type="button" aria-pressed={category === key}
            onClick={() => setCategory(key as ConnectorCategory | "all")}>{key === "all" ? text.allCategories : connectorCategories[key as ConnectorCategory]}</button>)}
        </div>
      </div>
      {available.length ? <ul className="connector-list" aria-label="Connectors">{available.map(row => <ConnectorCard key={row.id} row={row} signedIn={signedIn} />)}</ul>
        : <p className="settings-empty" role="status">{needle ? fill(text.noConnectorMatch, { query: query.trim() }) : text.allConnected}</p>}
    </section>
    <ConnectorServers rows={rows} signedIn={signedIn} />
  </section>;
}
