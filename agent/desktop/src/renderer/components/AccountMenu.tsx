import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { CreditCoins } from "./CreditCoins.js";
import { ArrowUpRight, ChevronLeft, ChevronRight, ChevronsUpDown, LogIn, RefreshCw, Settings, UserRound } from "lucide-react";
import type { DesktopState } from "../../shared.js";
import { openSettings as showSettings } from "./SettingsDialog.js";
import { accountText, type AccountText } from "./account-text.js";

/**
 * An item a variant adds to the account menu, in its own words. An item with `items` opens them in
 * place of the menu (a short submenu with a Back row); `marked` puts a dot on the item and on the row.
 */
export interface AccountMenuItem {
  id: string;
  label: string;
  icon?: ReactNode;
  onSelect?: () => void;
  marked?: boolean;
  items?: AccountMenuItem[];
}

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
  /** Items after Credits and plan (What's new, Help, updates). */
  items?: AccountMenuItem[];
  /** Items after Switch account (Sign out). */
  endItems?: AccountMenuItem[];
  /** The Back row of a submenu, and the row's description while an item is marked. */
  backLabel?: string;
  markLabel?: string;
  /** The person's photo (a data URL) in place of the generic face. */
  avatar?: string | null;
}

export function AccountMenu({ account, connected, signingIn, switchDisabled, onLogin, onCancel, onRefresh, onOpenCredits, text: words, peek, items = [], endItems = [], backLabel, markLabel, avatar }: Props) {
  const text = accountText(words);
  const [open, setOpenState] = useState(false);
  // The open submenu's item id, or null for the menu itself.
  const [page, setPage] = useState<string | null>(null);
  const setOpen = (next: boolean) => { setOpenState(next); if (!next) setPage(null); };
  const submenu = page ? items.find((item) => item.id === page) ?? endItems.find((item) => item.id === page) : undefined;
  const marked = [...items, ...endItems].some((item) => item.marked);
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

  const menu = useRef<HTMLDivElement>(null);
  // Opening a submenu, or coming back from one, puts focus on its first item.
  useEffect(() => {
    if (open) menu.current?.querySelector<HTMLButtonElement>("button:not(:disabled)")?.focus();
  }, [page]);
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
    if ((event.key === "Escape" || event.key === "ArrowLeft") && page) {
      event.preventDefault();
      setPage(null);
      return;
    }
    if (event.key === "ArrowRight" && !page) {
      const id = (document.activeElement as HTMLElement | null)?.dataset.submenu;
      if (id) { event.preventDefault(); setPage(id); }
      return;
    }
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
  function renderItem(item: AccountMenuItem) {
    if (item.items) return <button key={item.id} role="menuitem" aria-haspopup="menu" data-submenu={item.id} onClick={() => setPage(item.id)}>
      {item.icon}{item.label}{item.marked && <i className="account-menu-mark" aria-hidden="true" />}<ChevronRight size={13} className="ms-auto" aria-hidden /></button>;
    return <button key={item.id} role="menuitem" onClick={() => { setOpen(false); item.onSelect?.(); }}>
      {item.icon}{item.label}{item.marked && <i className="account-menu-mark ms-auto" aria-hidden="true" />}</button>;
  }
  return <div className="account-footer" ref={root} data-peek={peek ? "" : undefined}
    // Never while a button is held: a dragged conversation crosses the row on its way to the drop targets above it.
    onPointerEnter={(event) => { if (peek && event.pointerType !== "touch" && event.buttons === 0) showPeek(); }} onPointerLeave={hidePeek}>
    {peek?.(peekOpen)}
    {open && <div className="account-menu" id="account-menu" role="menu" aria-label={submenu?.label ?? text.account} onKeyDown={moveInMenu} ref={menu}
      onBlur={(event) => { if (event.relatedTarget && !root.current?.contains(event.relatedTarget)) setOpen(false); }}>
      {submenu ? <>
        <button role="menuitem" className="account-menu-back" onClick={() => setPage(null)}><ChevronLeft size={15} />{backLabel ?? text.account}</button>
        {(submenu.items ?? []).map(renderItem)}
      </> : <>
        <p className="account-menu-status" role="none"><i className={connected ? "connected" : ""} aria-hidden="true" />{statusSentence}</p>
        <button role="menuitem" ref={settingsItem} onClick={openSettings}><Settings size={15} />{text.settings}</button>
        <button role="menuitem" onClick={() => { setOpen(false); onOpenCredits(); }}><CreditCoins size={15} />{text.creditsAndPlan}<ArrowUpRight size={13} className="ms-auto text-muted" aria-hidden /></button>
        {items.map(renderItem)}
        {items.length > 0 && <hr className="account-menu-rule" />}
        <button role="menuitem" disabled={switchDisabled} onClick={() => { setOpen(false); onLogin(); }}><LogIn size={15} />{text.switchAccount}</button>
        {endItems.map(renderItem)}
      </>}
    </div>}
    {signingIn ? <button className="button w-full" onClick={onCancel}>{text.cancelSignIn}</button> : hasAccount ?
      <button ref={trigger} className="account-trigger" aria-label={label} aria-haspopup="menu" aria-expanded={open} aria-controls={open ? "account-menu" : undefined}
        aria-describedby={peekOpen ? "account-usage-card" : undefined} aria-description={marked ? markLabel : undefined} data-marked={marked || undefined}
        onFocus={() => { if (peek && trigger.current?.matches(":focus-visible")) showPeek(); }} onBlur={hidePeek}
        onClick={() => { setPeeking(false); setOpen(!open); }}
        onKeyDown={(event) => { if (event.key === "ArrowDown") { event.preventDefault(); setOpen(true); } else if (event.key === "Escape" && peekOpen) setPeeking(false); }}>
        {avatar ? <img className="account-avatar" src={avatar} alt="" /> : <UserRound size={17} aria-hidden />}<span className="account-copy"><strong title={label}>{label}</strong>
          <small title={statusSentence}><i className={connected ? "connected" : ""} aria-hidden="true" /><span>{status}</span></small></span>{marked && <i className="account-menu-mark" aria-hidden="true" />}<ChevronsUpDown size={13} aria-hidden />
      </button> : <div className="account-signed-out">
        <button className="button flex-1" disabled={switchDisabled} onClick={onLogin}><LogIn size={14} />{text.signIn}</button>
        <button className="icon-button" aria-label={text.refreshConnection} title={text.refreshConnection} onClick={onRefresh}><RefreshCw size={14} /></button>
        <button ref={trigger} className="icon-button" aria-label={text.settings} title={text.settings} onClick={openSettings}><Settings size={15} /></button>
      </div>}
  </div>;
}
