import { useId, useState, type FormEvent } from "react";
import { Check, Plus, Search, X } from "lucide-react";
import { connectorCategories, type ConnectorCategory } from "../../connector-directory.js";
import type { ConnectorStatus } from "../../shared.js";
import { ConnectorMark } from "./Connectors.js";

function ConnectorCard({ row, signedIn }: { row: ConnectorStatus; signedIn: boolean }) {
  const [setup, setSetup] = useState(false);
  const [clientId, setClientId] = useState("");
  const [problem, setProblem] = useState("");
  const [working, setWorking] = useState(false);
  const fieldId = useId();
  async function act(action: () => Promise<void>) {
    setWorking(true); setProblem("");
    try { await action(); setSetup(false); }
    catch (error) { setProblem((error as Error).message); }
    finally { setWorking(false); }
  }
  function connect() {
    if (!row.configured && !setup) { setSetup(true); return; }
    void act(() => window.desktop.connect(row.id, setup ? clientId.trim() : undefined));
  }
  const connected = Boolean(row.label);
  return <li className="connector-card" data-connector={row.id} data-state={row.pending ? "pending" : connected ? "connected" : "available"}>
    <div className="connector-card-main">
      <ConnectorMark id={row.id} name={row.name} />
      <div className="connector-copy">
        <strong>{row.name}{row.custom && <span className="connector-badge">Custom</span>}</strong>
        <p>{row.description}</p>
        {row.label && <small className="connector-account"><Check size={12} aria-hidden />{row.label}</small>}
        {row.kind === "slack" && row.configured && !row.label && !row.pending && signedIn && !setup &&
          <details className="connector-options"><summary>Advanced</summary>
            <button type="button" disabled={working} onClick={() => { setProblem(""); setSetup(true); }}>Use a different Slack client ID</button>
          </details>}
      </div>
      <div className="connector-actions">
        {row.pending ? <button type="button" className="button" onClick={() => void window.desktop.cancelConnect(row.id).catch((e: Error) => setProblem(e.message))}>Cancel</button> :
          connected || row.problem ? <details className="connector-manage"><summary className="button" aria-label={"Manage " + row.name}>Manage</summary>
            <div className="connector-manage-menu">
              <button type="button" disabled={working || !signedIn} onClick={connect}>Reconnect</button>
              <button type="button" disabled={working} onClick={() => void act(() => window.desktop.disconnect(row.id))}>{row.custom ? "Remove" : "Disconnect"}</button>
            </div></details> :
          <button className="button" type="button" disabled={!signedIn || working || setup} aria-label={"Connect " + row.name} onClick={connect}>Connect</button>}
      </div>
    </div>
    {row.pending && <div className="connector-note" role="status">{row.pending.code ? <>Enter <strong className="connector-code">{row.pending.code}</strong> on GitHub.</> : "Finish connecting in your browser."}</div>}
    {setup && !row.pending && !row.label && <form className="connector-setup" onSubmit={event => { event.preventDefault(); connect(); }}>
      <label htmlFor={fieldId}>{row.name} app client ID</label>
      <input id={fieldId} autoFocus required value={clientId} onChange={event => setClientId(event.target.value)} autoComplete="off" spellCheck={false} />
      <div><button className="button" type="button" onClick={() => { setClientId(""); setSetup(false); }}>Cancel</button><button className="button primary" type="submit" disabled={!signedIn || !clientId.trim() || working}>Continue in browser</button></div>
    </form>}
    {(problem || row.problem) && <p role="alert" className="connector-note connector-problem">{problem || row.problem}</p>}
  </li>;
}

function CustomConnectorForm({ signedIn, close }: { signedIn: boolean; close: () => void }) {
  const [name, setName] = useState("");
  const [url, setUrl] = useState("");
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState("");
  const id = useId();
  async function submit(event: FormEvent) {
    event.preventDefault();
    setWorking(true); setProblem("");
    try { await window.desktop.addConnector(name, url); close(); }
    catch (error) { setProblem((error as Error).message); }
    finally { setWorking(false); }
  }
  return <form className="custom-connector" aria-labelledby={id + "-title"} onSubmit={event => void submit(event)}>
    <div className="custom-connector-heading">
      <h4 id={id + "-title"}>Add custom connector</h4>
      <button type="button" className="icon-button" aria-label="Close custom connector form" onClick={close}><X size={15} /></button>
    </div>
    <p>Connect any remote MCP server that supports Streamable HTTP. If it needs a sign-in, your browser opens to authorize exp-code.</p>
    <div className="custom-connector-fields">
      <label>Name<input required autoFocus maxLength={60} value={name} onChange={event => setName(event.target.value)} placeholder="Acme tracker" autoComplete="off" /></label>
      <label>Remote MCP server URL<input required type="url" value={url} onChange={event => setUrl(event.target.value)} placeholder="https://mcp.example.com/mcp" autoComplete="off" spellCheck={false} /></label>
    </div>
    <p className="custom-connector-warning">Only add servers you trust. A connector can read and change data in the service it connects to, after you approve each tool in a chat.</p>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <div className="custom-connector-actions">
      <button type="button" className="button" onClick={close}>Cancel</button>
      <button type="submit" className="button primary" disabled={!signedIn || working || !name.trim() || !url.trim()}>{working ? "Connecting..." : "Add and connect"}</button>
    </div>
  </form>;
}

const categoryOf = (row: ConnectorStatus): ConnectorCategory | "custom" =>
  row.custom ? "custom" : row.kind === "github" ? "development" : row.kind === "slack" ? "productivity" : (row.category as ConnectorCategory | undefined) ?? "productivity";

export function ConnectorSettings({ rows, signedIn, problem }: { rows: ConnectorStatus[]; signedIn: boolean; problem: string }) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<ConnectorCategory | "all">("all");
  const [adding, setAdding] = useState(false);
  const needle = query.trim().toLowerCase();
  const matches = (row: ConnectorStatus) => !needle || [row.name, row.description, row.url ?? ""].some(text => text.toLowerCase().includes(needle));
  const active = rows.filter(row => row.label || row.pending || row.problem);
  const available = rows.filter(row => !active.includes(row) && matches(row) && (category === "all" || categoryOf(row) === category));
  return <section className="connector-panel" aria-label="Available connectors">
    <p className="settings-lede">{signedIn ? "Connect apps so exp-code can use their tools. New chats use your connected accounts automatically, and each chat asks before using a tool for the first time. To add a connection to an existing chat, choose Refresh connectors from its sidebar menu." : "Sign in to exp-code to connect your accounts."}</p>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    {active.length > 0 && <section className="connector-group" aria-labelledby="connectors-connected">
      <h4 id="connectors-connected">Connected</h4>
      <ul className="connector-list" aria-label="Connected connectors">{active.map(row => <ConnectorCard key={row.id} row={row} signedIn={signedIn} />)}</ul>
    </section>}
    <section className="connector-group" aria-labelledby="connectors-browse">
      <div className="connector-browse-heading">
        <h4 id="connectors-browse">Browse connectors</h4>
        {!adding && <button type="button" className="button" disabled={!signedIn} onClick={() => setAdding(true)}><Plus size={14} aria-hidden />Add custom connector</button>}
      </div>
      {adding && <CustomConnectorForm signedIn={signedIn} close={() => setAdding(false)} />}
      <div className="connector-filters">
        <label className="connector-search"><Search size={14} aria-hidden /><input type="search" aria-label="Search connectors" placeholder="Search connectors" value={query} onChange={event => setQuery(event.target.value)} /></label>
        <div className="connector-categories" role="group" aria-label="Filter by category">
          {(["all", ...Object.keys(connectorCategories)] as const).map(key => <button key={key} type="button" aria-pressed={category === key}
            onClick={() => setCategory(key as ConnectorCategory | "all")}>{key === "all" ? "All" : connectorCategories[key as ConnectorCategory]}</button>)}
        </div>
      </div>
      {available.length ? <ul className="connector-grid" aria-label="Connectors">{available.map(row => <ConnectorCard key={row.id} row={row} signedIn={signedIn} />)}</ul>
        : <p className="settings-empty" role="status">{needle ? `No connectors match “${query.trim()}”. You can add any remote MCP server as a custom connector.` : "Every connector in this category is connected."}</p>}
    </section>
  </section>;
}
