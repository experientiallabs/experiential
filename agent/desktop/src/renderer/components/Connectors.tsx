import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { Check, ChevronDown, Plug } from "lucide-react";
import { toolDisplayName, toolRequestAction } from "../../connector-writes.js";
import { connectorIds, type ToolApproval, type ToolDecision, type ConnectorId, type ConnectorStatus } from "../../shared.js";
import githubMark from "../assets/github.svg";
import slackMark from "../assets/slack.svg";
import { BrandMark } from "./BrandMark.js";

const providers = {
  github: { name: "GitHub", icon: githubMark, description: "Work on issues, commit code to branches, and open and review pull requests." },
  slack: { name: "Slack", icon: slackMark, description: "Read channels and DMs you authorize. Send messages as yourself." },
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
    void act(() => window.desktop.connect(row.id, setup ? clientId.trim() : undefined));
  }
  return <li>
    <div className="connector-row">
      <span className="connector-logo"><img src={icon} alt="" /></span>
      <div className="connector-copy"><strong>{name}</strong><p>{description}</p>
        {row.label && <small><Check size={12} />{row.label}</small>}
        {row.id === "slack" && row.configured && !row.label && !row.pending && signedIn && !setup &&
          <details className="connector-options"><summary>Advanced</summary>
            <button type="button" disabled={working} onClick={() => { setProblem(""); setSetup(true); }}>Use a different Slack client ID</button>
          </details>}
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
      <div><button className="button" type="button" onClick={() => { setClientId(""); setSetup(false); }}>Cancel</button><button className="button" type="submit" disabled={!signedIn || !clientId.trim() || working}>Continue in browser</button></div>
    </form>}
    {(problem || row.problem) && <p role="alert" className="connector-note">{problem || row.problem}</p>}
  </li>;
}

export function ConnectorSettings({ rows, signedIn, problem }: { rows: ConnectorStatus[]; signedIn: boolean; problem: string }) {
  return <section className="connector-panel" aria-label="Available connectors">
    <p>{signedIn ? "Choose which connections to use in each chat. The first time a chat uses a tool, it asks for your approval." : "Sign in to exp-code to connect your accounts."}</p>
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

function AllowToolButton({ disabled, decide }: { disabled: boolean; decide: (decision: ToolDecision) => void }) {
  const menuId = useId();
  const toggle = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);

  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    const popup = menu.current;
    if (!popup) return;
    const open = popup.matches(":popover-open");
    if (event.key === "Escape" && open) {
      event.preventDefault();
      event.stopPropagation();
      popup.hidePopover();
      toggle.current?.focus();
      return;
    }
    if (!open && (event.target !== toggle.current || !["ArrowDown", "ArrowUp"].includes(event.key))) return;
    const items = Array.from(popup.querySelectorAll("button"));
    const current = items.indexOf(document.activeElement as HTMLButtonElement);
    let next: number;
    switch (event.key) {
      case "ArrowDown": next = (current + 1) % items.length; break;
      case "ArrowUp": next = current <= 0 ? items.length - 1 : current - 1; break;
      case "Home": next = 0; break;
      case "End": next = items.length - 1; break;
      default: return;
    }
    event.preventDefault();
    if (!open) toggle.current?.click();
    items[next]?.focus();
  }

  return <div className="tool-allow-split" onKeyDown={navigate} onBlur={event => {
    if (!event.currentTarget.contains(event.relatedTarget) && menu.current?.matches(":popover-open")) menu.current.hidePopover();
  }}>
    <button type="button" className="button primary" disabled={disabled} onClick={() => decide("allow-chat")}>Allow for this chat</button>
    <button type="button" className="button primary tool-allow-toggle" ref={toggle} disabled={disabled}
      aria-label="Approval options" title="Approval options" aria-haspopup="menu" popoverTarget={menuId}><ChevronDown aria-hidden size={13} /></button>
    <div ref={menu} id={menuId} popover="auto" className="tool-allow-menu" role="menu" aria-label="Approval options"
      onToggle={event => {
        const popup = event.currentTarget;
        if (event.newState === "open" && !popup.contains(document.activeElement)) popup.querySelector("button")?.focus({ preventScroll: true });
      }}>
      <button type="button" role="menuitem" tabIndex={-1} disabled={disabled} onClick={() => decide("allow-once")}>Allow once</button>
      <button type="button" role="menuitem" tabIndex={-1} disabled={disabled} onClick={() => decide("allow-chat")}>Allow for this chat</button>
    </div>
  </div>;
}

export function ToolReview({ review, focusComposer }: { review: ToolApproval; focusComposer: () => void }) {
  const [expanded, setExpanded] = useState(false);
  const [deciding, setDeciding] = useState(false);
  const [problem, setProblem] = useState("");
  const provider = review.provider === "local" ? null : providers[review.provider];
  async function decide(decision: ToolDecision) {
    if (deciding) return;
    setDeciding(true);
    setProblem("");
    focusComposer();
    try { await window.desktop.decideTool(review.id, decision); }
    catch (error) { setProblem((error as Error).message); setDeciding(false); }
  }
  return <section className="tool-review" aria-label="Tool approval" aria-describedby="tool-scope"
    onKeyDown={event => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); void decide("deny"); } }}>
    <div className="tool-review-bar">
      <div className="tool-review-heading">
        <span className="tool-review-mark">{provider
          ? <img className={review.provider} src={provider.icon} alt={provider.name} /> : <BrandMark />}</span>
        <div>
          <h2>{toolRequestAction(review)}</h2>
          <p id="tool-scope">Allow this chat to use the <code title={review.tool}>{toolDisplayName(review.tool)}</code> tool again.</p>
        </div>
      </div>
      <div className="tool-review-actions">
        <button type="button" className="tool-review-details" aria-expanded={expanded} aria-controls="tool-request-arguments" onClick={() => setExpanded(!expanded)}>
          Details <ChevronDown aria-hidden size={13} />
        </button>
        <button type="button" className="button" disabled={deciding} onClick={() => void decide("deny")}>Deny</button>
        <AllowToolButton disabled={deciding} decide={decide} />
      </div>
    </div>
    <div id="tool-request-arguments" hidden={!expanded}>
      {expanded && <>
        <p>{provider?.name ?? "exp-code"} · {review.account} · <code>{review.tool}</code></p>
        {review.provider === "local" && review.tool === "bash" && <p>Shell commands run with your user permissions.</p>}
        <pre>{JSON.stringify(review.arguments, null, 2)}</pre>
      </>}
    </div>
    {problem && <p role="alert">{problem}</p>}
  </section>;
}
