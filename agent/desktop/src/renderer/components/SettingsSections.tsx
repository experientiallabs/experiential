import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ArrowUpRight, FileText, LogIn, RefreshCw, Trash2, UserRound } from "lucide-react";
import type { AboutInfo, AccountUsage, ConnectorStatus, Conversation, DesktopState, SkillSummary } from "../../shared.js";
import { BrandMark } from "./BrandMark.js";
import { folderName } from "./ProjectList.js";
import { catalog, SkillManager } from "./SkillsPanel.js";
import { fill, useSheetText } from "./settings-text.js";
import { useT } from "../crew/locales/use-locale.js";
import { formatCredits } from "../ui/index.js";

// The settings layout primitives live in the shared ui layer; the classic sheet uses the same ones.
export { SettingsRow, SettingsSection as SettingsGroup } from "../ui/Settings.js";
import { SettingsRow, SettingsSection as SettingsGroup } from "../ui/Settings.js";

export function AccountSection({ account, connected, signingIn, switchDisabled, onLogin, onCancel, onRefresh, onOpenCredits, models, connectors }: {
  account: DesktopState["account"]; connected: boolean; signingIn: boolean; switchDisabled: boolean;
  onLogin: () => void; onCancel: () => void; onRefresh: () => void; onOpenCredits: () => void;
  /** The account at a glance: how many models it can call and apps are connected. */
  models?: number; connectors?: readonly ConnectorStatus[];
}) {
  const text = useSheetText();
  const t = useT();
  const apps = connectors?.filter((row) => row.connectionId && row.enabled !== false).length;
  const [usage, setUsage] = useState<AccountUsage | null>(null);
  const hasAccount = connected || account !== null;
  useEffect(() => {
    if (!connected) { setUsage(null); return; }
    let current = true;
    void window.desktop.accountUsage().then(value => { if (current) setUsage(value); }, () => { if (current) setUsage(null); });
    return () => { current = false; };
  }, [connected, account?.label]);
  const kind = account?.kind === "workspace" ? text.workspace : text.signedInAs;
  return <>
    <SettingsGroup>
      <div className="settings-identity">
        <span className="settings-avatar" aria-hidden><UserRound size={20} /></span>
        <div className="min-w-0 flex-1">
          <small>{hasAccount ? kind : text.account}</small>
          <strong title={account?.label}>{account?.label ?? (connected ? text.connectedAccount : text.notSignedIn)}</strong>
        </div>
        {signingIn ? <button type="button" className="button" onClick={onCancel}>{text.cancelSignIn}</button>
          : <button type="button" className="button" disabled={switchDisabled} onClick={onLogin}><LogIn size={14} aria-hidden />{hasAccount ? text.switchAccount : text.signIn}</button>}
      </div>
    </SettingsGroup>
    <SettingsGroup title={text.connection}>
      <SettingsRow title={text.remoteGateway} description={text.remoteGatewayHint}>
        <span className="settings-status" data-connected={connected || undefined}><i aria-hidden />{connected ? text.connected : hasAccount ? text.offline : text.signInToConnect}</span>
        <button type="button" className="icon-button" aria-label={text.refreshConnection} title={text.refreshConnection} onClick={onRefresh}><RefreshCw size={14} /></button>
      </SettingsRow>
      {connected && models !== undefined && <SettingsRow title={t("models.glanceModels")}><span className="settings-value">{t("models.glanceReady", { count: models })}</span></SettingsRow>}
      {apps !== undefined && <SettingsRow title={t("models.glanceApps")}><span className="settings-value">{t("models.glanceConnected", { count: apps })}</span></SettingsRow>}
    </SettingsGroup>
    <SettingsGroup title={text.planAndCredits}>
      <SettingsRow title={text.creditBalance} description={text.creditBalanceHint}>
        <span className="settings-value">{usage?.balanceCredits != null ? fill(text.credits, { amount: formatCredits(usage.balanceCredits) }) : connected ? text.unavailable : text.signInToView}</span>
      </SettingsRow>
      <SettingsRow title={text.creditsAndPlan}>
        <button type="button" className="button" onClick={onOpenCredits}>{text.openWebsite}<ArrowUpRight size={13} aria-hidden /></button>
      </SettingsRow>
    </SettingsGroup>
  </>;
}

export function SkillsSection() {
  const text = useSheetText();
  const scopeLabels = { chat: text.scopeChat, app: text.scopeApp, builtin: text.scopeBuiltin };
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
      <SettingsRow title={text.skillLibrary} description={text.skillLibraryHint}>
        <button type="button" className="button" onClick={() => setManaging(true)}>{text.manageSkills}</button>
      </SettingsRow>
    </SettingsGroup>
    {error && <p role="alert" className="connector-problem">{error}</p>}
    {skills && <SettingsGroup title={text.skills}>
      <ul className="settings-skill-list" aria-label={text.skills}>{all.map(skill => <li key={`${skill.scope}/${skill.name}`}>
        <div className="min-w-0 flex-1"><strong>{skill.title}</strong>{skill.description && <p>{skill.description}</p>}</div>
        <small>{scopeLabels[skill.scope]}</small>
      </li>)}</ul>
    </SettingsGroup>}
    {managing && <SkillManager id={null} items={all} copies={copies} close={() => setManaging(false)} changed={() => setRevision(value => value + 1)} />}
  </>;
}

export function ArchiveSection({ conversations, onAction }: { conversations: Conversation[]; onAction: (thread: Conversation, action: "restore" | "delete") => Promise<void> }) {
  const t = useT();
  const archived = conversations.filter(thread => thread.archived);
  return <>
    <p className="settings-lede">{t("classic.archive.lede")}</p>
    {archived.length === 0 ? <p className="settings-empty" role="status">{t("classic.archive.empty")}</p> :
      <SettingsGroup><ul className="settings-archive-list" aria-label={t("classic.archive.list")}>{archived.map(thread => <li key={thread.id}>
        <div className="settings-thread"><strong title={thread.title}>{thread.title}</strong><small title={thread.workspace}>{thread.temporary ? t("classic.archive.temporary") : folderName(thread.workspace)}</small></div>
        <button type="button" className="button" aria-label={t("classic.archive.restoreNamed", { title: thread.title })} onClick={() => void onAction(thread, "restore")}>{t("classic.archive.restore")}</button>
        <button type="button" className="icon-button settings-delete" aria-label={t("classic.archive.deleteNamed", { title: thread.title })} title={t("classic.archive.deleteConversation")} onClick={() => void onAction(thread, "delete")}><Trash2 size={14} /></button>
      </li>)}</ul></SettingsGroup>}
  </>;
}

export function AboutSection() {
  const text = useSheetText();
  const [about, setAbout] = useState<AboutInfo | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let current = true;
    void window.desktop.about().then(value => { if (current) setAbout(value); }, () => { if (current) setProblem(text.versionProblem); });
    return () => { current = false; };
  }, []);
  return <>
    <SettingsGroup>
      <div className="settings-identity">
        <BrandMark className="h-10 w-10" />
        <div className="min-w-0 flex-1"><strong>Exp Desktop</strong><small>{about ? fill(text.versionLine, { version: about.version }) : problem || text.readingVersion}</small></div>
      </div>
    </SettingsGroup>
    {about && <SettingsGroup title={text.details}>
      <SettingsRow title="Electron"><span className="settings-value">{about.electron}</span></SettingsRow>
      <SettingsRow title="Chromium"><span className="settings-value">{about.chrome}</span></SettingsRow>
      <SettingsRow title="Node.js"><span className="settings-value">{about.node}</span></SettingsRow>
      <SettingsRow title={text.platform}><span className="settings-value">{about.platform}</span></SettingsRow>
    </SettingsGroup>}
    <SettingsGroup title={text.legal}>
      <SettingsRow title={text.notices} description={text.noticesHint}>
        <button type="button" className="button" onClick={() => void window.desktop.openNotices().catch((error: Error) => setProblem(error.message))}><FileText size={13} aria-hidden />{text.viewNotices}</button>
      </SettingsRow>
    </SettingsGroup>
    {problem && about && <p role="alert" className="connector-problem">{problem}</p>}
  </>;
}
