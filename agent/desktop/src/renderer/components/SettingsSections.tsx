import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ArrowUpRight, FileText, LogIn, RefreshCw, Trash2, UserRound } from "lucide-react";
import type { AboutInfo, AccountUsage, Conversation, DesktopState, SkillSummary } from "../../shared.js";
import { BrandMark } from "./BrandMark.js";
import { folderName } from "./ProjectList.js";
import { catalog, SkillManager } from "./SkillsPanel.js";

/** One labeled row: what the setting is on the left, its value or control on the right. */
export function SettingsRow({ title, description, children }: { title: ReactNode; description?: ReactNode; children?: ReactNode }) {
  return <div className="settings-row">
    <div className="settings-row-copy"><div className="settings-row-title">{title}</div>{description && <p>{description}</p>}</div>
    {children && <div className="settings-row-control">{children}</div>}
  </div>;
}

export function SettingsGroup({ title, children }: { title?: string; children: ReactNode }) {
  return <section className="settings-group" aria-label={title}>{title && <h4>{title}</h4>}<div className="settings-card">{children}</div></section>;
}

const credits = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

export function AccountSection({ account, connected, signingIn, switchDisabled, onLogin, onCancel, onRefresh, onOpenCredits }: {
  account: DesktopState["account"]; connected: boolean; signingIn: boolean; switchDisabled: boolean;
  onLogin: () => void; onCancel: () => void; onRefresh: () => void; onOpenCredits: () => void;
}) {
  const [usage, setUsage] = useState<AccountUsage | null>(null);
  const hasAccount = connected || account !== null;
  useEffect(() => {
    if (!connected) { setUsage(null); return; }
    let current = true;
    void window.desktop.accountUsage().then(value => { if (current) setUsage(value); }, () => { if (current) setUsage(null); });
    return () => { current = false; };
  }, [connected, account?.label]);
  const kind = account?.kind === "workspace" ? "Workspace" : "Signed in as";
  return <>
    <SettingsGroup>
      <div className="settings-identity">
        <span className="settings-avatar" aria-hidden><UserRound size={20} /></span>
        <div className="min-w-0 flex-1">
          <small>{hasAccount ? kind : "Account"}</small>
          <strong title={account?.label}>{account?.label ?? (connected ? "Connected account" : "Not signed in")}</strong>
        </div>
        {signingIn ? <button type="button" className="button" onClick={onCancel}>Cancel sign-in</button>
          : <button type="button" className="button" disabled={switchDisabled} onClick={onLogin}><LogIn size={14} aria-hidden />{hasAccount ? "Switch account" : "Sign in"}</button>}
      </div>
    </SettingsGroup>
    <SettingsGroup title="Connection">
      <SettingsRow title="Remote gateway" description="Models run through the Experiential gateway. Local files and commands stay on this computer.">
        <span className="settings-status" data-connected={connected || undefined}><i aria-hidden />{connected ? "Connected" : hasAccount ? "Offline" : "Sign in to connect"}</span>
        <button type="button" className="icon-button" aria-label="Refresh connection" title="Refresh connection" onClick={onRefresh}><RefreshCw size={14} /></button>
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title="Plan and credits">
      <SettingsRow title="Credit balance" description="Credits pay for model usage. Buy credits or change your plan on the Experiential website.">
        <span className="settings-value">{usage?.balanceCredits != null ? `${credits.format(usage.balanceCredits)} credits` : connected ? "Unavailable" : "Sign in to view"}</span>
      </SettingsRow>
      <SettingsRow title="Credits and plan">
        <button type="button" className="button" onClick={onOpenCredits}>Open website<ArrowUpRight size={13} aria-hidden /></button>
      </SettingsRow>
    </SettingsGroup>
  </>;
}

const scopeLabels = { chat: "This chat", app: "All chats", builtin: "Built-in" };

export function SkillsSection() {
  const [skills, setSkills] = useState<SkillSummary[] | null>(null);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  const [managing, setManaging] = useState(false);
  const { all, copies } = useMemo(() => catalog(skills ?? []), [skills]);
  useEffect(() => {
    let current = true;
    window.desktop.skills(null).then(next => { if (current) { setSkills(next); setError(""); } }, (failure: Error) => { if (current) setError(failure.message); });
    return () => { current = false; };
  }, [revision]);
  return <>
    <SettingsGroup>
      <SettingsRow title="Skill library" description="Skills are reusable instructions you can run from the Skills tab beside any chat. Skills saved for all chats appear here with the built-in ones.">
        <button type="button" className="button" onClick={() => setManaging(true)}>Manage skills</button>
      </SettingsRow>
    </SettingsGroup>
    {error && <p role="alert" className="connector-problem">{error}</p>}
    {skills && <SettingsGroup title={`${all.length} ${all.length === 1 ? "skill" : "skills"}`}>
      <ul className="settings-skill-list" aria-label="Skills">{all.map(skill => <li key={`${skill.scope}/${skill.name}`}>
        <div className="min-w-0 flex-1"><strong>{skill.title}</strong>{skill.description && <p>{skill.description}</p>}</div>
        <small>{scopeLabels[skill.scope]}</small>
      </li>)}</ul>
    </SettingsGroup>}
    {managing && <SkillManager id={null} items={all} copies={copies} close={() => setManaging(false)} changed={() => setRevision(value => value + 1)} />}
  </>;
}

export function ArchiveSection({ conversations, onAction }: { conversations: Conversation[]; onAction: (thread: Conversation, action: "restore" | "delete") => Promise<void> }) {
  const archived = conversations.filter(thread => thread.archived);
  return <>
    <p className="settings-lede">Archived conversations are hidden from the sidebar. Restore one to continue it, or delete it permanently.</p>
    {archived.length === 0 ? <p className="settings-empty" role="status">No archived conversations.</p> :
      <SettingsGroup><ul className="settings-archive-list" aria-label="Archived conversations">{archived.map(thread => <li key={thread.id}>
        <div className="settings-thread"><strong title={thread.title}>{thread.title}</strong><small title={thread.workspace}>{thread.temporary ? "Temporary folder" : folderName(thread.workspace)}</small></div>
        <button type="button" className="button" aria-label={`Restore ${thread.title}`} onClick={() => void onAction(thread, "restore")}>Restore</button>
        <button type="button" className="icon-button settings-delete" aria-label={`Delete ${thread.title}`} title="Delete conversation" onClick={() => void onAction(thread, "delete")}><Trash2 size={14} /></button>
      </li>)}</ul></SettingsGroup>}
  </>;
}

export function AboutSection() {
  const [about, setAbout] = useState<AboutInfo | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let current = true;
    void window.desktop.about().then(value => { if (current) setAbout(value); }, () => { if (current) setProblem("Could not read the app version."); });
    return () => { current = false; };
  }, []);
  return <>
    <SettingsGroup>
      <div className="settings-identity">
        <BrandMark className="h-10 w-10" />
        <div className="min-w-0 flex-1"><strong>exp-code</strong><small>{about ? `Version ${about.version}` : problem || "Reading version..."}</small></div>
      </div>
    </SettingsGroup>
    {about && <SettingsGroup title="Details">
      <SettingsRow title="Version"><span className="settings-value">{about.version}</span></SettingsRow>
      <SettingsRow title="Electron"><span className="settings-value">{about.electron}</span></SettingsRow>
      <SettingsRow title="Chromium"><span className="settings-value">{about.chrome}</span></SettingsRow>
      <SettingsRow title="Node.js"><span className="settings-value">{about.node}</span></SettingsRow>
      <SettingsRow title="Platform"><span className="settings-value">{about.platform}</span></SettingsRow>
    </SettingsGroup>}
    <SettingsGroup title="Legal">
      <SettingsRow title="Open-source notices" description="exp-code is licensed under Apache 2.0 and includes open-source software under their own licenses.">
        <button type="button" className="button" onClick={() => void window.desktop.openNotices().catch((error: Error) => setProblem(error.message))}><FileText size={13} aria-hidden />View notices</button>
      </SettingsRow>
    </SettingsGroup>
    {problem && about && <p role="alert" className="connector-problem">{problem}</p>}
  </>;
}
