import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { X } from "lucide-react";
import type { BrowserCard } from "../../../main/crew/browser/api.js";
import { browserApi } from "./state.js";

/** The page's request on top of the live view: one at a time, the newest first. */
export function PageCards({ botId, cards }: { botId: string; cards: BrowserCard[] }) {
  // Requests that need an answer come before notices.
  const ordered = [...cards].sort((a, b) => Number(isNotice(a)) - Number(isNotice(b)));
  const card = ordered[0];
  if (!card) return null;
  return <div className="bb-card" role={isNotice(card) ? "status" : "dialog"} aria-label={cardTitle(card)}>
    <CardBody key={card.id} botId={botId} card={card} />
    {ordered.length > 1 && <span className="bb-card-more">{ordered.length - 1} more</span>}
  </div>;
}

const isNotice = (card: BrowserCard) => card.kind === "copied" || card.kind === "download" || card.kind === "passkey" || card.kind === "blocked";
function cardTitle(card: BrowserCard): string {
  switch (card.kind) {
    case "dialog": return card.type === "beforeunload" ? "Leave this page?" : card.type === "alert" ? "The page says" : card.type === "confirm" ? "The page asks" : "The page asks for text";
    case "file": return card.multiple ? "The page asks for files" : "The page asks for a file";
    case "auth": return "Sign in to this site";
    case "select": return "Choose an option";
    case "copied": return "The page copied text";
    case "download": return `Downloaded ${card.name}`;
    case "passkey": return "This browser can't use your passkey";
    case "blocked": return "Not opened";
  }
}

function CardBody({ botId, card }: { botId: string; card: BrowserCard }) {
  const [text, setText] = useState(card.kind === "dialog" ? card.defaultValue : "");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const first = useRef<HTMLElement | null>(null);
  useEffect(() => { first.current?.focus(); }, []);
  async function answer(reply: Parameters<typeof browserApi.answer>[2]) {
    setBusy(true); setProblem("");
    try { await browserApi.answer(botId, card.id, reply); } catch (error) { setProblem((error as Error).message); setBusy(false); }
  }
  const dismiss = <button type="button" className="icon-button bb-card-close" aria-label="Dismiss" onClick={() => void answer({ accept: false })}><X size={14} /></button>;
  const title = <strong className="bb-card-title">{cardTitle(card)}</strong>;
  switch (card.kind) {
    case "dialog": return <form onSubmit={(event) => { event.preventDefault(); void answer({ accept: true, text }); }}>
      {title}
      {card.message && <p className="bb-card-text">{card.message}</p>}
      {card.type === "prompt" && <input ref={(node) => { first.current = node; }} className="bb-input" aria-label="Dialog response" value={text} onChange={(event) => setText(event.target.value)} />}
      <div className="bb-card-actions">
        {card.type !== "alert" && <button type="button" className="button" disabled={busy} onClick={() => void answer({ accept: false })}>{card.type === "beforeunload" ? "Stay" : "Cancel"}</button>}
        <button type="submit" ref={(node) => { if (card.type !== "prompt") first.current = node; }} className="button primary" disabled={busy}>{card.type === "beforeunload" ? "Leave" : "OK"}</button>
      </div>
      {problem && <p role="alert" className="bb-problem">{problem}</p>}
    </form>;
    case "file": return <>
      {title}
      <p className="bb-card-text">Only the {card.multiple ? "files" : "file"} you pick reach the page.</p>
      <div className="bb-card-actions">
        <button type="button" className="button" disabled={busy} onClick={() => void answer({ accept: false })}>Cancel</button>
        <button type="button" ref={(node) => { first.current = node; }} className="button primary" disabled={busy}
          onClick={() => { setBusy(true); void browserApi.chooseFiles(botId, card.id).catch((error: Error) => { setProblem(`Could not send the files to the page: ${error.message}`); setBusy(false); }); }}>
          Choose {card.multiple ? "files" : "file"}
        </button>
      </div>
      {problem && <p role="alert" className="bb-problem">{problem}</p>}
    </>;
    case "auth": return <form onSubmit={(event) => { event.preventDefault(); void answer({ accept: true, username, password }); }}>
      {title}
      <p className="bb-card-text">{card.origin} asks for “{card.realm || "a sign-in"}”</p>
      <div className="bb-card-fields">
        <input ref={(node) => { first.current = node; }} className="bb-input" aria-label="Username" placeholder="Username" autoComplete="off" value={username} onChange={(event) => setUsername(event.target.value)} />
        <input className="bb-input" type="password" aria-label="Password" placeholder="Password" autoComplete="off" value={password} onChange={(event) => setPassword(event.target.value)} />
      </div>
      <div className="bb-card-actions">
        <button type="button" className="button" disabled={busy} onClick={() => void answer({ accept: false })}>Cancel</button>
        <button type="submit" className="button primary" disabled={busy || !username}>Sign in</button>
      </div>
    </form>;
    case "select": return <SelectCard card={card} choose={(values) => void answer({ accept: values !== null, ...(values ? { values } : {}) })} />;
    case "copied": return <div className="bb-card-row">
      <span className="min-w-0 flex-1">{title}<span className="bb-card-text block truncate">{card.text}</span></span>
      <button type="button" className="button" onClick={() => void navigator.clipboard.writeText(card.text).then(() => answer({ accept: true }), () => setProblem("Could not copy."))}>Copy</button>
      {dismiss}
    </div>;
    case "download": return <div className="bb-card-row">
      <span className="min-w-0 flex-1">{title}<span className="bb-card-text block">Saved in the bot's folder.</span></span>
      <button type="button" className="button" onClick={() => void browserApi.openFolder(botId)}>Show</button>
      {dismiss}
    </div>;
    case "passkey": return <div className="bb-card-row">
      <span className="min-w-0 flex-1">{title}<span className="bb-card-text block">Take control and choose another way to sign in on the page.</span></span>
      {dismiss}
    </div>;
    case "blocked": return <div className="bb-card-row">
      <span className="min-w-0 flex-1">{title}<span className="bb-card-text block">{card.reason}</span></span>
      {dismiss}
    </div>;
  }
}

/** A page's dropdown, which the live view cannot draw, as a keyboard-friendly list. */
function SelectCard({ card, choose }: { card: Extract<BrowserCard, { kind: "select" }>; choose: (values: string[] | null) => void }) {
  const options = card.options;
  const [active, setActive] = useState(Math.max(0, options.findIndex((option) => option.selected)));
  const list = useRef<HTMLUListElement>(null);
  useEffect(() => { list.current?.focus(); }, []);
  useEffect(() => { list.current?.querySelector(`[data-index="${active}"]`)?.scrollIntoView({ block: "nearest" }); }, [active]);
  const move = (by: number) => {
    let next = active;
    for (let step = 0; step < options.length; step++) { next = (next + by + options.length) % options.length; if (!options[next]!.disabled) break; }
    setActive(next);
  };
  const keys = (event: KeyboardEvent) => {
    if (event.key === "ArrowDown") { event.preventDefault(); move(1); }
    else if (event.key === "ArrowUp") { event.preventDefault(); move(-1); }
    else if (event.key === "Enter" || event.key === " ") { event.preventDefault(); const option = options[active]; if (option && !option.disabled) choose([option.value]); }
    else if (event.key === "Escape") { event.preventDefault(); choose(null); }
  };
  return <>
    <div className="bb-card-row"><strong className="bb-card-title min-w-0 flex-1">Choose an option</strong>
      <button type="button" className="icon-button bb-card-close" aria-label="Cancel" onClick={() => choose(null)}><X size={14} /></button></div>
    <ul ref={list} className="bb-options" role="listbox" tabIndex={0} aria-label="Options" aria-activedescendant={`bb-option-${card.id}-${active}`} onKeyDown={keys}>
      {options.map((option, index) => <li key={`${option.value}-${index}`} id={`bb-option-${card.id}-${index}`} data-index={index} role="option" aria-selected={option.selected} aria-disabled={option.disabled || undefined}
        data-active={index === active || undefined} onMouseEnter={() => setActive(index)} onClick={() => { if (!option.disabled) choose([option.value]); }}>{option.label || option.value}</li>)}
    </ul>
  </>;
}
