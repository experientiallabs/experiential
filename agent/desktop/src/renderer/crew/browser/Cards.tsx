import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { X } from "lucide-react";
import { IconButton } from "../../ui/index.js";
import type { BrowserCard } from "../../../main/crew/browser/api.js";
import { t, useT } from "../locales/use-locale.js";
import { browserApi } from "./state.js";

/**
 * The page's requests and notices, one at a time, requests first. `show` picks which: the panel shows
 * notices (its requests dock above the message box), the dock shows requests, the full window both.
 */
export function PageCards({ botId, cards, show, docked = false }: { botId: string; cards: BrowserCard[]; show: "asks" | "notices" | "all"; docked?: boolean }) {
  useT();
  // Downloads are toasts, never cards.
  const shown = cards.filter((card) => card.kind !== "download" && (show === "all" || (show === "notices") === isNotice(card)));
  const ordered = [...shown].sort((a, b) => Number(isNotice(a)) - Number(isNotice(b)));
  const card = ordered[0];
  if (!card) return null;
  return <div className="bb-card" data-docked={docked || undefined} role={isNotice(card) ? "status" : "dialog"} aria-label={cardTitle(card)}>
    <CardBody key={card.id} botId={botId} card={card} />
    {ordered.length > 1 && <span className="bb-card-more">{t("computer.browser.moreRequests", { count: ordered.length - 1 })}</span>}
  </div>;
}

const isNotice = (card: BrowserCard) => card.kind === "copied" || card.kind === "download" || card.kind === "passkey" || card.kind === "blocked";
function cardTitle(card: BrowserCard): string {
  switch (card.kind) {
    case "dialog": return card.type === "beforeunload" ? t("browser.card.leaveTitle") : card.type === "alert" ? t("browser.card.says") : card.type === "confirm" ? t("browser.card.asks") : t("browser.card.asksText");
    case "file": return card.multiple ? t("browser.card.asksFiles") : t("browser.card.asksFile");
    case "auth": return t("browser.card.auth");
    case "select": return t("browser.card.select");
    case "copied": return t("browser.card.copied");
    case "download": return t("browser.card.downloaded", { name: card.name });
    case "passkey": return t("browser.card.passkey");
    case "blocked": return t("browser.card.blocked");
  }
}

function CardBody({ botId, card }: { botId: string; card: BrowserCard }) {
  const t = useT();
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
  const dismiss = <IconButton size={24} label={t("browser.card.dismiss")} icon={<X size={14} />} onClick={() => void answer({ accept: false })} />;
  const title = <strong className="bb-card-title">{cardTitle(card)}</strong>;
  switch (card.kind) {
    case "dialog": return <form onSubmit={(event) => { event.preventDefault(); void answer({ accept: true, text }); }}>
      {title}
      {card.message && <p className="bb-card-text">{card.message}</p>}
      {card.type === "prompt" && <input ref={(node) => { first.current = node; }} className="bb-input" aria-label={t("browser.card.response")} value={text} onChange={(event) => setText(event.target.value)} />}
      <div className="bb-card-actions">
        {card.type !== "alert" && <button type="button" className="button sm" disabled={busy} onClick={() => void answer({ accept: false })}>{card.type === "beforeunload" ? t("browser.card.stay") : t("common.cancel")}</button>}
        <button type="submit" ref={(node) => { if (card.type !== "prompt") first.current = node; }} className="button sm primary" disabled={busy}>{card.type === "beforeunload" ? t("browser.card.leave") : t("browser.card.ok")}</button>
      </div>
      {problem && <p role="alert" className="bb-problem">{problem}</p>}
    </form>;
    case "file": return <>
      {title}
      <p className="bb-card-text">{card.multiple ? t("browser.card.filesOnly") : t("browser.card.fileOnly")}</p>
      <div className="bb-card-actions">
        <button type="button" className="button sm" disabled={busy} onClick={() => void answer({ accept: false })}>{t("common.cancel")}</button>
        <button type="button" ref={(node) => { first.current = node; }} className="button sm primary" disabled={busy}
          onClick={() => { setBusy(true); void browserApi.chooseFiles(botId, card.id).catch((error: Error) => { setProblem(t("browser.card.filesFailed", { problem: error.message })); setBusy(false); }); }}>
          {card.multiple ? t("browser.card.chooseFiles") : t("browser.card.chooseFile")}
        </button>
      </div>
      {problem && <p role="alert" className="bb-problem">{problem}</p>}
    </>;
    case "auth": return <form onSubmit={(event) => { event.preventDefault(); void answer({ accept: true, username, password }); }}>
      {title}
      <p className="bb-card-text">{card.realm ? t("browser.card.realm", { origin: card.origin, realm: card.realm }) : t("browser.card.realmNone", { origin: card.origin })}</p>
      <div className="bb-card-fields">
        <input ref={(node) => { first.current = node; }} className="bb-input" aria-label={t("browser.card.username")} placeholder={t("browser.card.username")} autoComplete="off" value={username} onChange={(event) => setUsername(event.target.value)} />
        <input className="bb-input" type="password" aria-label={t("browser.card.password")} placeholder={t("browser.card.password")} autoComplete="off" value={password} onChange={(event) => setPassword(event.target.value)} />
      </div>
      <div className="bb-card-actions">
        <button type="button" className="button sm" disabled={busy} onClick={() => void answer({ accept: false })}>{t("common.cancel")}</button>
        <button type="submit" className="button sm primary" disabled={busy || !username}>{t("browser.card.signIn")}</button>
      </div>
    </form>;
    case "select": return <SelectCard card={card} choose={(values) => void answer({ accept: values !== null, ...(values ? { values } : {}) })} />;
    case "copied": return <div className="bb-card-row">
      <span className="min-w-0 flex-1">{title}<span className="bb-card-text block truncate">{card.text}</span></span>
      <button type="button" className="button sm" onClick={() => void navigator.clipboard.writeText(card.text).then(() => answer({ accept: true }), () => setProblem(t("browser.card.copyFailed")))}>{t("browser.card.copy")}</button>
      {dismiss}
    </div>;
    case "download": return <div className="bb-card-row">
      <span className="min-w-0 flex-1">{title}<span className="bb-card-text block">{t("browser.card.saved")}</span></span>
      <button type="button" className="button sm" onClick={() => void browserApi.openFolder(botId)}>{t("browser.card.show")}</button>
      {dismiss}
    </div>;
    case "passkey": return <div className="bb-card-row">
      <span className="min-w-0 flex-1">{title}<span className="bb-card-text block">{t("browser.card.passkeyLine")}</span></span>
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
  const t = useT();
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
    <div className="bb-card-row"><strong className="bb-card-title min-w-0 flex-1">{t("browser.card.select")}</strong>
      <IconButton size={24} label={t("common.cancel")} icon={<X size={14} />} onClick={() => choose(null)} /></div>
    <ul ref={list} className="bb-options" role="listbox" tabIndex={0} aria-label={t("browser.card.options")} aria-activedescendant={`bb-option-${card.id}-${active}`} onKeyDown={keys}>
      {options.map((option, index) => <li key={`${option.value}-${index}`} id={`bb-option-${card.id}-${index}`} data-index={index} role="option" aria-selected={option.selected} aria-disabled={option.disabled || undefined}
        data-active={index === active || undefined} onMouseEnter={() => setActive(index)} onClick={() => { if (!option.disabled) choose([option.value]); }}>{option.label || option.value}</li>)}
    </ul>
  </>;
}
