import { useEffect, useRef, useSyncExternalStore, type KeyboardEvent } from "react";
import { X } from "lucide-react";
import type { ConnectorStatus, Conversation, DesktopState } from "../../shared.js";
import { AppearancePicker } from "./AppearancePicker.js";
import { BrowserAccessSetting } from "./BrowserAccessSetting.js";
import { useBackdropClose } from "./dialog-backdrop.js";
import { ConnectorSettings } from "./SettingsConnectors.js";
import { AboutSection, AccountSection, ArchiveSection, SettingsGroup, SkillsSection } from "./SettingsSections.js";

export const settingsSections = ["general", "account", "connectors", "skills", "archived", "about"] as const;
export type SettingsSection = typeof settingsSections[number];
const sections: Record<SettingsSection, { label: string }> = {
  general: { label: "General" },
  account: { label: "Account" },
  connectors: { label: "Connectors" },
  skills: { label: "Skills" },
  archived: { label: "Archived conversations" },
  about: { label: "About" },
};

export interface SettingsProps {
  section: SettingsSection;
  onSection: (section: SettingsSection) => void;
  onClosed: () => void;
  account: DesktopState["account"];
  connected: boolean;
  signingIn: boolean;
  switchDisabled: boolean;
  conversations: Conversation[];
  connectors: ConnectorStatus[];
  connectorProblem: string;
  onLogin: () => void;
  onCancel: () => void;
  onRefresh: () => void;
  onAction: (thread: Conversation, action: "restore" | "delete") => Promise<void>;
  onOpenCredits: () => void;
}

let request: { section: SettingsSection; returnFocus: HTMLElement | null } | null = null;
const listeners = new Set<() => void>();
function publish(next: typeof request) { request = next; for (const listener of listeners) listener(); }

/**
 * Opens the settings sheet, or switches its section when it is already open. Focus returns to
 * `returnFocus` (or to whatever had focus) when it closes.
 */
export function openSettings(section: SettingsSection = "general", returnFocus?: HTMLElement | null) {
  publish({ section, returnFocus: request?.returnFocus ?? returnFocus ?? (document.activeElement instanceof HTMLElement ? document.activeElement : null) });
}

/**
 * Hosts the settings sheet at the app root, outside the sidebar, so it stays open when the sidebar
 * collapses at narrow widths. The application menu's Settings item (Cmd+, or Ctrl+,) opens it too.
 */
export function SettingsHost(props: Omit<SettingsProps, "section" | "onSection" | "onClosed">) {
  const current = useSyncExternalStore(listener => { listeners.add(listener); return () => listeners.delete(listener); }, () => request);
  useEffect(() => window.desktop.onEvent(event => { if (event.type === "open-settings" && !request) openSettings("general"); }), []);
  if (!current) return null;
  return <SettingsDialog {...props} onLogin={() => { publish(null); props.onLogin(); }} section={current.section} onSection={section => publish({ ...current, section })} onClosed={() => {
    const focus = current.returnFocus;
    publish(null);
    if (focus?.isConnected) focus.focus();
  }} />;
}

/** The settings sheet: a section list on the left and the chosen section on the right. Esc, the close button, or a click outside closes it. */
export function SettingsDialog(props: SettingsProps) {
  const { section, onSection, onClosed, conversations } = props;
  const dialog = useRef<HTMLDialogElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const backdrop = useBackdropClose(() => dialog.current?.close());
  const archivedCount = conversations.filter(thread => thread.archived).length;

  useEffect(() => {
    const node = dialog.current;
    if (!node || node.open) return;
    node.showModal();
    node.querySelector<HTMLButtonElement>(`#settings-tab-${section}`)?.focus();
  }, []);
  useEffect(() => { content.current?.scrollTo({ top: 0 }); }, [section]);

  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    const index = settingsSections.indexOf(section);
    let next: number;
    switch (event.key) {
      case "ArrowDown": case "ArrowRight": next = (index + 1) % settingsSections.length; break;
      case "ArrowUp": case "ArrowLeft": next = (index + settingsSections.length - 1) % settingsSections.length; break;
      case "Home": next = 0; break;
      case "End": next = settingsSections.length - 1; break;
      default: return;
    }
    event.preventDefault();
    const id = settingsSections[next]!;
    onSection(id);
    event.currentTarget.querySelector<HTMLButtonElement>("#settings-tab-" + id)?.focus();
  }

  const { label } = sections[section];
  return <dialog ref={dialog} className="settings-sheet" aria-labelledby="settings-title" {...backdrop}
    // React propagates a nested dialog's close (Manage skills) through the component tree; only this dialog's own close counts.
    onClose={event => { if (event.target === event.currentTarget) onClosed(); }}>
    <nav className="settings-nav" aria-labelledby="settings-title">
      <h2 id="settings-title">Settings</h2>
      <div role="tablist" aria-orientation="vertical" aria-label="Settings sections" onKeyDown={navigate}>
        {settingsSections.map(id => {
          const { label: name } = sections[id];
          return <button key={id} type="button" role="tab" id={"settings-tab-" + id} aria-controls={"settings-panel-" + id} aria-selected={section === id}
            tabIndex={section === id ? 0 : -1} onClick={() => onSection(id)} aria-describedby={id === "archived" ? "settings-archive-count" : undefined}>
            <span>{name}</span>
            {id === "archived" && <span id="settings-archive-count" className="settings-nav-count" aria-hidden>{archivedCount}</span>}
          </button>;
        })}
      </div>
    </nav>
    <div className="settings-main">
      <header className="settings-main-header">
        <h3>{label}</h3>
        <button type="button" className="icon-button" aria-label="Close settings" title="Close (Esc)" onClick={() => dialog.current?.close()}><X size={18} /></button>
      </header>
      <div ref={content} className="settings-content" role="tabpanel" id={"settings-panel-" + section} aria-labelledby={"settings-tab-" + section}>
        <SectionBody {...props} />
      </div>
    </div>
  </dialog>;
}

function SectionBody(props: SettingsProps) {
  switch (props.section) {
    case "general": return <>
      <SettingsGroup><div className="settings-row"><AppearancePicker /></div></SettingsGroup>
      <SettingsGroup title="Chrome"><div className="settings-row settings-row-stack"><BrowserAccessSetting /></div></SettingsGroup>
      <SettingsGroup title="Keyboard">
        <div className="settings-row"><div className="settings-row-copy"><div className="settings-row-title">Open settings</div></div><kbd className="settings-kbd">{navigator.platform.startsWith("Mac") ? "⌘ ," : "Ctrl ,"}</kbd></div>
      </SettingsGroup>
    </>;
    case "account": return <AccountSection {...props} />;
    case "connectors": return <ConnectorSettings rows={props.connectors} signedIn={props.connected && !props.signingIn} problem={props.connectorProblem} />;
    case "skills": return <SkillsSection />;
    case "archived": return <ArchiveSection conversations={props.conversations} onAction={props.onAction} />;
    case "about": return <AboutSection />;
  }
}
