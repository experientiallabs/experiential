import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { Archive, ArchiveRestore, Check, ChevronLeft, ChevronRight, ChevronsUpDown, Folder, LogIn, RefreshCw, Settings, Trash2, UserRound, X } from "lucide-react";
import type { ConnectorStatus, Conversation, DesktopState } from "../../shared.js";
import { ConnectorSettings } from "./Connectors.js";
import { folderName } from "./ProjectList.js";
import { AppearancePicker } from "./AppearancePicker.js";
import { BrowserAccessSetting } from "./BrowserAccessSetting.js";

interface Props {
  connectors: ConnectorStatus[];
  connectorProblem: string;
  account: DesktopState["account"];
  connected: boolean;
  signingIn: boolean;
  switchDisabled: boolean;
  conversations: Conversation[];
  onLogin: () => void;
  onCancel: () => void;
  onRefresh: () => void;
  onAction: (thread: Conversation, action: "restore" | "delete") => Promise<void>;
}

export function AccountMenu({ account, connected, signingIn, switchDisabled, conversations, connectors, connectorProblem, onLogin, onCancel, onRefresh, onAction }: Props) {
  const [open, setOpen] = useState(false);
  const [showArchive, setShowArchive] = useState(false);
  const [tab, setTab] = useState<"general" | "connectors">("general");
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const settingsItem = useRef<HTMLButtonElement>(null);
  const settings = useRef<HTMLDialogElement>(null);
  const archiveLink = useRef<HTMLButtonElement>(null);
  const back = useRef<HTMLButtonElement>(null);
  const archived = conversations.filter((thread) => thread.archived);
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

  useLayoutEffect(() => {
    const dialog = settings.current;
    if (dialog?.open && (dialog === document.activeElement || !dialog.contains(document.activeElement))) {
      (showArchive ? back : archiveLink).current?.focus();
    }
  }, [showArchive, archived.length]);

  function openSettings() {
    setOpen(false);
    settings.current?.showModal();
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
    <dialog ref={settings} className="settings-dialog" aria-labelledby="settings-title" onClose={() => {
      setShowArchive(false);
      setTab("general");
      trigger.current?.focus();
    }}>
      <header>
        {showArchive && <button ref={back} className="icon-button" aria-label="Back to settings" onClick={() => setShowArchive(false)}><ChevronLeft size={17} /></button>}
        <h2 id="settings-title" className="flex-1">{showArchive ? "Archived conversations" : "Settings"}</h2>
        <button className="icon-button" aria-label="Close settings" onClick={() => settings.current?.close()}><X size={18} /></button>
      </header>
      {!showArchive && <div role="tablist" aria-label="Settings sections" className="settings-tabs" onKeyDown={event => {
        if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) return;
        event.preventDefault();
        const next = event.key === "Home" ? "general" : event.key === "End" ? "connectors" : tab === "general" ? "connectors" : "general";
        setTab(next); event.currentTarget.querySelector<HTMLButtonElement>("#settings-tab-" + next)?.focus();
      }}>
        {(["general", "connectors"] as const).map(id => <button role="tab" id={"settings-tab-" + id} aria-controls={"settings-panel-" + id}
          aria-selected={tab === id} tabIndex={tab === id ? 0 : -1} key={id} onClick={() => setTab(id)}>{id === "general" ? "General" : "Connectors"}</button>)}
      </div>}
      {showArchive ? <section className="settings-section">
        {archived.length === 0 ? <p className="settings-empty" role="status">No archived conversations.</p> :
        <ul className="settings-archive-list" aria-label="Archived conversations" tabIndex={0}>{archived.map((thread) => <li key={thread.id}>
          <div className="settings-thread"><strong title={thread.title}>{thread.title}</strong><small title={thread.workspace}><Folder size={12} />{thread.temporary ? "Temporary folder" : folderName(thread.workspace)}</small></div>
          <button className="restore-button" aria-label={`Restore ${thread.title}`} onClick={() => void onAction(thread, "restore")}><ArchiveRestore size={13} />Restore</button>
          <button className="icon-button settings-delete" aria-label={`Delete ${thread.title}`} title="Delete conversation" onClick={() => void onAction(thread, "delete")}><Trash2 size={14} /></button>
        </li>)}</ul>}
      </section> : tab === "connectors" ? <div role="tabpanel" id="settings-panel-connectors" aria-labelledby="settings-tab-connectors">
        <ConnectorSettings rows={connectors} signedIn={connected && !signingIn} problem={connectorProblem} />
      </div> : <div role="tabpanel" id="settings-panel-general" aria-labelledby="settings-tab-general">
        <section className="settings-section"><h3>Account</h3>
          <dl><div><dt>{account?.kind === "workspace" ? "Workspace" : "Signed in as"}</dt><dd>{account?.label ?? (connected ? "Connected account" : "Signed out")}</dd></div>
            <div><dt>Remote gateway</dt><dd><span className="settings-connection">{connected && <Check size={13} />}{connected ? "Connected" : "Offline"}</span>
            <button className="icon-button" aria-label="Refresh connection" title="Refresh connection" onClick={onRefresh}><RefreshCw size={13} /></button></dd></div></dl>
        </section>
        <div className="settings-section"><AppearancePicker /></div>
        <section className="settings-section"><BrowserAccessSetting /></section>
        <button ref={archiveLink} className="settings-section settings-archive-link" aria-describedby="settings-archive-count" onClick={() => setShowArchive(true)}>
          <Archive size={15} aria-hidden />Archived conversations
          <span id="settings-archive-count" aria-hidden>{archived.length}</span><ChevronRight size={15} aria-hidden />
        </button>
      </div>}
    </dialog>
  </div>;
}
