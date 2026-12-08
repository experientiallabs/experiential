import { useEffect, useRef, useState } from "react";
import { Check, ChevronDown, Plug } from "lucide-react";
import { describeToolRequest } from "../../connector-writes.js";
import { connectorIds, type ToolApproval, type ConnectorId, type ConnectorStatus } from "../../shared.js";
import githubMark from "../assets/github.svg";
import slackMark from "../assets/slack.svg";
import { BrandMark } from "./BrandMark.js";

const providers = {
  github: { name: "GitHub", icon: githubMark, description: "Work on issues, commit code to branches, and open and review pull requests." },
  slack: { name: "Slack", icon: slackMark, description: "Search public channels, read threads, and send messages." },
};
const defaults: ConnectorStatus[] = connectorIds.map(id => ({ id, configured: false }));

export function useConnectors() {
  const [rows, setRows] = useState<ConnectorStatus[]>(defaults);
  const [problem, setProblem] = useState("");
  const [review, setReview] = useState<ToolApproval | null>(null);
  useEffect(() => {
    let statusVersion = 0, reviewVersion = 0;
    function readStatus() {
      const v = ++statusVersion;
      void window.desktop.connectors().then(result => { if (v === statusVersion) { setRows(result); setProblem(""); } },
        (error: Error) => { if (v === statusVersion) { setRows(defaults); setProblem(error.message); } });
    }
    function readReview() {
      const v = ++reviewVersion;
      void window.desktop.toolReview().then(result => { if (v === reviewVersion) setReview(result); },
        (error: Error) => { if (v === reviewVersion) setProblem(error.message); });
    }
    const stop = window.desktop.onEvent(event => {
      if (event.type === "connectors-changed") readStatus();
      if (event.type === "tool-review") readReview();
    });
    readStatus(); readReview();
    return () => { statusVersion++; reviewVersion++; stop(); };
  }, []);
  return { rows, problem, review };
}

function ConnectorRow({ row, signedIn }: { row: ConnectorStatus; signedIn: boolean }) {
  const [setup, setSetup] = useState(false);
  const [clientId, setClientId] = useState("");
  const [problem, setProblem] = useState("");
  const [working, setWorking] = useState(false);
  const { name, icon, description } = providers[row.id];
  async function act(action: () => Promise<void>) {
    setWorking(true); setProblem("");
    try { await action(); setSetup(false); }
    catch (error) { setProblem((error as Error).message); }
    finally { setWorking(false); }
  }
  function connect() {
    if (!row.configured && !setup) { setSetup(true); return; }
    void act(() => window.desktop.connect(row.id, clientId.trim() || undefined));
  }
  return <li>
    <div className="connector-row">
      <span className="connector-logo"><img src={icon} alt="" /></span>
      <div className="connector-copy"><strong>{name}</strong><p>{description}</p>
        {row.label && <small><Check size={12} />{row.label}</small>}
      </div>
      {row.pending ? <button type="button" className="button" onClick={() => void window.desktop.cancelConnect(row.id).catch((e: Error) => setProblem(e.message))}>Cancel</button> :
        row.label || row.problem ? <details className="connector-manage"><summary className="button">Manage</summary>
          <button type="button" disabled={working || !signedIn} onClick={connect}>Reconnect</button>
          <button type="button" disabled={working} onClick={() => void act(() => window.desktop.disconnect(row.id))}>Disconnect</button></details> :
        <button className="button" type="button" disabled={!signedIn || working || setup} aria-label={"Connect " + name} onClick={connect}>Connect</button>}
    </div>
    {row.pending && <div className="connector-note" role="status">{row.pending.code ? <>Enter <strong className="connector-code">{row.pending.code}</strong> on GitHub.</> : "Finish connecting in your browser."}</div>}
    {setup && !row.pending && !row.label && <form className="connector-setup" onSubmit={event => { event.preventDefault(); connect(); }}>
      <label>{name} app client ID<input autoFocus required value={clientId} onChange={event => setClientId(event.target.value)} autoComplete="off" spellCheck={false} /></label>
      <div><button className="button" type="button" onClick={() => setSetup(false)}>Cancel</button><button className="button" type="submit" disabled={!clientId.trim() || working}>Continue in browser</button></div>
    </form>}
    {(problem || row.problem) && <p role="alert" className="connector-note">{problem || row.problem}</p>}
  </li>;
}

export function ConnectorSettings({ rows, signedIn, problem }: { rows: ConnectorStatus[]; signedIn: boolean; problem: string }) {
  return <section className="connector-panel" aria-label="Available connectors">
    <p>{signedIn ? "Choose which connections to use in each chat. The first time a chat uses a tool, it asks for your approval." : "Sign in to EXP Code to connect your accounts."}</p>
    {problem && <p role="alert">{problem}</p>}
    <ul aria-label="Connectors" tabIndex={0}>{rows.map(row => <ConnectorRow key={row.id} row={row} signedIn={signedIn} />)}</ul>
  </section>;
}

export function ChatConnectors({ rows, value, change, disabled }: { rows: ConnectorStatus[]; value: ConnectorId[]; change: (ids: ConnectorId[]) => void; disabled: boolean }) {
  const root = useRef<HTMLDetailsElement>(null);
  const connected = rows.filter(row => row.label);
  useEffect(() => {
    function outside(event: PointerEvent) { if (root.current && event.target instanceof Node && !root.current.contains(event.target)) root.current.open = false; }
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, []);
  if (!connected.length) return null;
  return <details className="chat-connectors" ref={root} onKeyDown={event => { if (event.key === "Escape" && root.current) { root.current.open = false; root.current.querySelector("summary")?.focus(); } }}>
    <summary aria-label="Chat connectors" className="button"><Plug size={14} />Connectors{value.length ? " · " + value.length : ""}</summary>
    <fieldset><legend>Use in this chat</legend>{connected.map(row => <label key={row.id}><input type="checkbox" checked={value.includes(row.id)} disabled={disabled}
      onChange={event => change(event.target.checked ? [...value, row.id] : value.filter(id => id !== row.id))} />{providers[row.id].name}</label>)}</fieldset>
  </details>;
}

export function ToolReview({ review, focusComposer }: { review: ToolApproval; focusComposer: () => void }) {
  const [expanded, setExpanded] = useState(false);
  const [deciding, setDeciding] = useState(false);
  const [problem, setProblem] = useState("");
  const { action, destination, summary } = describeToolRequest(review);
  const provider = review.provider === "local" ? null : providers[review.provider];
  async function decide(approved: boolean) {
    if (deciding) return;
    setDeciding(true);
    setProblem("");
    focusComposer();
    try { await window.desktop.decideTool(review.id, approved); }
    catch (error) { setProblem((error as Error).message); setDeciding(false); }
  }
  return <section className="tool-review" aria-label="Tool approval" aria-describedby="tool-scope"
    onKeyDown={event => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); void decide(false); } }}>
    <div className="tool-review-scroll">
      <div className="tool-review-heading">
        <span className="tool-review-mark" aria-hidden="true">{provider
          ? <img className={review.provider} src={provider.icon} alt="" /> : <BrandMark />}</span>
        <div className="tool-review-title"><p>{provider ? <>{provider.name}<span> · </span>{review.account}</> : "EXP Code"}</p>
          <h2>{action}?</h2>
        </div>
        <button type="button" className="tool-review-details" aria-expanded={expanded} aria-controls="tool-request-arguments" onClick={() => setExpanded(!expanded)}>
          Details <ChevronDown aria-hidden size={13} />
        </button>
      </div>
      {destination && <p className="tool-review-destination" dir="auto">{destination}</p>}
      {typeof summary === "string" && summary && <p className="tool-review-excerpt" dir="auto">{summary}</p>}
      <div id="tool-request-arguments" hidden={!expanded}>
        {expanded && <><code>{review.tool}</code><pre>{JSON.stringify(review.arguments, null, 2)}</pre></>}
      </div>
      {problem && <p role="alert">{problem}</p>}
    </div>
    <div className="tool-review-footer">
      <p id="tool-scope">{review.provider === "local" && review.tool === "bash"
        ? <>Allow includes later shell commands with your user permissions.</>
        : <>Allow includes later calls to <code>{review.tool}</code> in this chat.</>}</p>
      <div className="tool-review-actions">
        <button type="button" className="button" disabled={deciding} onClick={() => void decide(false)}>Deny</button>
        <button type="button" className="button primary" disabled={deciding} onClick={() => void decide(true)}>Allow for this chat</button>
      </div>
    </div>
  </section>;
}
