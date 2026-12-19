import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { CreditCoins } from "./CreditCoins.js";
import { ArrowUpRight, ChevronsUpDown, LogIn, RefreshCw, Settings, UserRound } from "lucide-react";
import type { DesktopState } from "../../shared.js";
import { openSettings as showSettings } from "./SettingsDialog.js";
import { accountText, type AccountText } from "./account-text.js";

interface Props {
  account: DesktopState["account"];
  connected: boolean;
  signingIn: boolean;
  switchDisabled: boolean;
  onLogin: () => void;
  onCancel: () => void;
  onRefresh: () => void;
  onOpenCredits: () => void;
  /** The footer's words in the window's language (English by default). */
  text?: Partial<AccountText>;
  /**
   * A card the account row shows on hover or focus while its menu is closed (Crew's credits and
   * daily plan, `AccountUsageCard`); its element carries `id="account-usage-card"`.
   */
  peek?: (open: boolean) => ReactNode;
}

export function AccountMenu({ account, connected, signingIn, switchDisabled, onLogin, onCancel, onRefresh, onOpenCredits, text: words, peek }: Props) {
  const text = accountText(words);
  const [open, setOpen] = useState(false);
  const [peeking, setPeeking] = useState(false);
  const leaving = useRef<number | undefined>(undefined);
  const showPeek = () => { window.clearTimeout(leaving.current); setPeeking(true); };
  const hidePeek = () => { window.clearTimeout(leaving.current); leaving.current = window.setTimeout(() => setPeeking(false), 120); };
  useEffect(() => () => window.clearTimeout(leaving.current), []);
  // A press anywhere else (a click, the start of a drag) puts the card away: it opened from focus and would cover the sidebar.
  useEffect(() => {
    if (!peeking) return;
    const away = (event: PointerEvent) => { if (event.target instanceof Node && !root.current?.contains(event.target)) setPeeking(false); };
    document.addEventListener("pointerdown", away, true);
    return () => document.removeEventListener("pointerdown", away, true);
  }, [peeking]);
  const peekOpen = !!peek && peeking && !open;
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const settingsItem = useRef<HTMLButtonElement>(null);
  const label = account?.label ?? text.account;
  const hasAccount = connected || account !== null;
  // The footer says one short word beside the dot; the full sentence is its tooltip and the menu's first line.
  const status = connected ? text.connectedShort : text.notConnected;
  const statusSentence = connected ? text.connected : text.notConnected;

  useEffect(() => {
    if (!open) return;
    settingsItem.current?.focus();
    function dismiss(event: PointerEvent) {
      if (event.target instanceof Node && !root.current?.contains(event.target)) setOpen(false);
    }
    document.addEventListener("pointerdown", dismiss);
    return () => document.removeEventListener("pointerdown", dismiss);
  }, [open]);

  function openSettings() {
    setOpen(false);
    showSettings("general", trigger.current);
  }
  function moveInMenu(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      setOpen(false);
      trigger.current?.focus();
      return;
    }
    const items = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button:not(:disabled)'));
    const index = items.indexOf(document.activeElement as HTMLButtonElement);
    let next: number;
    switch (event.key) {
      case "ArrowDown": next = (index + 1) % items.length; break;
      case "ArrowUp": next = (index + items.length - 1) % items.length; break;
      case "Home": next = 0; break;
      case "End": next = items.length - 1; break;
      default: return;
    }
    event.preventDefault();
    items[next]?.focus();
  }
  return <div className="account-footer" ref={root} data-peek={peek ? "" : undefined}
    // Never while a button is held: a dragged conversation crosses the row on its way to the drop targets above it.
    onPointerEnter={(event) => { if (peek && event.pointerType !== "touch" && event.buttons === 0) showPeek(); }} onPointerLeave={hidePeek}>
    {peek?.(peekOpen)}
    {open && <div className="account-menu" id="account-menu" role="menu" aria-label={text.account} onKeyDown={moveInMenu}
      onBlur={(event) => { if (event.relatedTarget && !root.current?.contains(event.relatedTarget)) setOpen(false); }}>
      <p className="account-menu-status" role="none"><i className={connected ? "connected" : ""} aria-hidden="true" />{statusSentence}</p>
      <button role="menuitem" ref={settingsItem} onClick={openSettings}><Settings size={15} />{text.settings}</button>
      <button role="menuitem" onClick={() => { setOpen(false); onOpenCredits(); }}><CreditCoins size={15} />{text.creditsAndPlan}<ArrowUpRight size={13} className="ms-auto text-muted" aria-hidden /></button>
      <button role="menuitem" disabled={switchDisabled} onClick={() => { setOpen(false); onLogin(); }}><LogIn size={15} />{text.switchAccount}</button>
    </div>}
    {signingIn ? <button className="button w-full" onClick={onCancel}>{text.cancelSignIn}</button> : hasAccount ?
      <button ref={trigger} className="account-trigger" aria-label={label} aria-haspopup="menu" aria-expanded={open} aria-controls={open ? "account-menu" : undefined}
        aria-describedby={peekOpen ? "account-usage-card" : undefined}
        onFocus={() => { if (peek && trigger.current?.matches(":focus-visible")) showPeek(); }} onBlur={hidePeek}
        onClick={() => { setPeeking(false); setOpen(!open); }}
        onKeyDown={(event) => { if (event.key === "ArrowDown") { event.preventDefault(); setOpen(true); } else if (event.key === "Escape" && peekOpen) setPeeking(false); }}>
        <UserRound size={17} aria-hidden /><span className="account-copy"><strong title={label}>{label}</strong>
          <small title={statusSentence}><i className={connected ? "connected" : ""} aria-hidden="true" /><span>{status}</span></small></span><ChevronsUpDown size={13} aria-hidden />
      </button> : <div className="account-signed-out">
        <button className="button flex-1" disabled={switchDisabled} onClick={onLogin}><LogIn size={14} />{text.signIn}</button>
        <button className="icon-button" aria-label={text.refreshConnection} title={text.refreshConnection} onClick={onRefresh}><RefreshCw size={14} /></button>
        <button ref={trigger} className="icon-button" aria-label={text.settings} title={text.settings} onClick={openSettings}><Settings size={15} /></button>
      </div>}
  </div>;
}
