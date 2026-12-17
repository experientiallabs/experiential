import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { CreditCoins } from "./CreditCoins.js";
import { ArrowUpRight, ChevronsUpDown, LogIn, RefreshCw, Settings, UserRound } from "lucide-react";
import type { DesktopState } from "../../shared.js";
import { openSettings as showSettings } from "./SettingsDialog.js";

interface Props {
  account: DesktopState["account"];
  connected: boolean;
  signingIn: boolean;
  switchDisabled: boolean;
  onLogin: () => void;
  onCancel: () => void;
  onRefresh: () => void;
  onOpenCredits: () => void;
}

export function AccountMenu({ account, connected, signingIn, switchDisabled, onLogin, onCancel, onRefresh, onOpenCredits }: Props) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const settingsItem = useRef<HTMLButtonElement>(null);
  const label = account?.label ?? "Account";
  const hasAccount = connected || account !== null;
  const status = connected ? "Remote gateway connected" : "Not connected";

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
  return <div className="account-footer" ref={root}>
    {open && <div className="account-menu" id="account-menu" role="menu" aria-label="Account" onKeyDown={moveInMenu}
      onBlur={(event) => { if (event.relatedTarget && !root.current?.contains(event.relatedTarget)) setOpen(false); }}>
      <button role="menuitem" ref={settingsItem} onClick={openSettings}><Settings size={15} />Settings</button>
      <button role="menuitem" onClick={() => { setOpen(false); onOpenCredits(); }}><CreditCoins size={15} />Credits and plan<ArrowUpRight size={13} className="ml-auto text-muted" aria-hidden /></button>
      <button role="menuitem" disabled={switchDisabled} onClick={() => { setOpen(false); onLogin(); }}><LogIn size={15} />Switch account</button>
    </div>}
    {signingIn ? <button className="button w-full" onClick={onCancel}>Cancel sign-in</button> : hasAccount ?
      <button ref={trigger} className="account-trigger" aria-label={label} aria-haspopup="menu" aria-expanded={open} aria-controls={open ? "account-menu" : undefined}
        onClick={() => setOpen(!open)} onKeyDown={(event) => { if (event.key === "ArrowDown") { event.preventDefault(); setOpen(true); } }}>
        <UserRound size={17} aria-hidden /><span className="account-copy"><strong title={label}>{label}</strong>
          <small><i className={connected ? "connected" : ""} />{status}</small></span><ChevronsUpDown size={13} aria-hidden />
      </button> : <div className="account-signed-out">
        <button className="button flex-1" disabled={switchDisabled} onClick={onLogin}><LogIn size={14} />Sign in</button>
        <button className="icon-button" aria-label="Refresh connection" title="Refresh connection" onClick={onRefresh}><RefreshCw size={14} /></button>
        <button ref={trigger} className="icon-button" aria-label="Settings" title="Settings" onClick={openSettings}><Settings size={15} /></button>
      </div>}
  </div>;
}
