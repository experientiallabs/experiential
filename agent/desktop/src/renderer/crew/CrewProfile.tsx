import { Fragment, useEffect, useRef, useState } from "react";
import { CopyPlus, MoreHorizontal, Settings } from "lucide-react";
import type { ConnectorStatus, Conversation, CrewBot, CrewChannel, SkillRef } from "../../shared.js";
import { openSettings, readAdvanced, useSettingsOpen } from "../components/SettingsDialog.js";
import { ConnectorMark } from "../components/Connectors.js";
import { ToolGrantList, useToolGrants } from "../components/ConnectorAccounts.js";
import { openConnectorSettings } from "../components/connector-fixes.js";
import { grantToBot } from "./features/connect/regrant.js";
import { BotAvatar, ChannelAvatar, avatarState } from "./Avatar.js";
import { uniqueTabs } from "./TabRow.js";
import { Button, IconButton, Menu, Switch, tabPanelId, Tabs, useMenu, type MenuEntry } from "../ui/index.js";
import { tabId } from "../ui/Tabs.js";
import { profilePages } from "./slots/profile-tabs.js";
import type { ProfileTabProps } from "./slots/types.js";
import { useCrewShell, type CrewShell } from "./shell.js";
import { useCrewView } from "./view.js";
import { openWorkFor } from "./workspace/WorkView.js";
import { CopyAccess } from "./features/connect/CopyAccess.js";
import { t, useT } from "./locales/use-locale.js";

/** The connected apps a bot may use, each with a Use switch; apps not connected stay in Settings. */
export function Connectors({ bot, conversation, rows, changed }: { bot: CrewBot; conversation: Conversation | undefined; rows: ConnectorStatus[]; changed: (problem?: string) => void }) {
  const t = useT();
  // One key per chosen account, so a bot can use one account of an app and not another.
  const chosen = new Set(conversation?.connectors?.map((choice) => `${choice.id}/${choice.connectionId}`) ?? []);
  const grants = useToolGrants({ conversationId: bot.conversationId });
  const [advanced] = useState(readAdvanced);
  // D-014: copying this bot's access to one app to other bots.
  const [copying, setCopying] = useState<ConnectorStatus | null>(null);
  const roster = useCrewView().roster;
  const connected = rows.flatMap((row) => {
    const accounts = row.enabled === false ? [] : (row.accounts ?? []).filter((account) => !account.signedOut);
    return accounts.length ? [{ row, accounts }] : [];
  });
  // Apps this bot uses that stopped working (a sign-in that ended, a server off or missing its key): kept in
  // the list with the one action that fixes them, instead of vanishing from it.
  const signedOut = (row: ConnectorStatus) => row.enabled !== false && conversation?.connectors?.some((choice) => choice.id === row.id
    && !(row.accounts ?? []).some((account) => !account.signedOut && account.connectionId === choice.connectionId));
  const needing = rows.filter((row) => conversation?.connectors?.some((choice) => choice.id === row.id)
    && (row.missingKeys?.length || row.keysRefused || (row.enabled === false && row.offReason) || signedOut(row)));
  const [fixing, setFixing] = useState<string | null>(null);
  async function reconnect(row: ConnectorStatus) {
    setFixing(row.id);
    try {
      await window.desktop.connect(row.id);
      if ((await window.desktop.connectors()).find((entry) => entry.id === row.id)?.connectionId) await grantToBot(bot.id, row.id);
      changed();
    } catch (error) { changed((error as Error).message); }
    finally { setFixing(null); }
  }
  // A server's account is its host: the server's kind stands in for it, the host only in Advanced mode (N20).
  const accountLine = (row: ConnectorStatus, label: string) => row.kind !== "remote" || advanced ? label : row.custom ? t("shellui.profile.customServer") : "";
  async function toggle(keys: string[], on: boolean) {
    const next = [...chosen].filter((entry) => !keys.includes(entry));
    try { await window.desktop.crew.setConnectors(bot.id, on ? [...next, ...keys] : next); changed(); }
    catch (error) { changed((error as Error).message); }
  }
  // "Connect an app…" from this bot: an account connected while Settings is open goes to this bot only.
  const allKeys = rows.flatMap((row) => (row.accounts ?? []).filter((account) => !account.signedOut).map((account) => `${row.id}/${account.connectionId}`));
  const waiting = useRef<Set<string> | null>(null);
  const settingsOpen = useSettingsOpen();
  useEffect(() => {
    const before = waiting.current;
    if (!before) return;
    const added = allKeys.filter((key) => !before.has(key));
    if (added.length) { waiting.current = null; void toggle(added, true); }
    else if (!settingsOpen) waiting.current = null;
  }, [allKeys.join("|"), settingsOpen]);
  const connectApp = () => { waiting.current = new Set(allKeys); openSettings("connectors"); };
  // Drawn as the Connectors section of the bot's settings, which names it.
  return <div className="flex flex-col">
    {connected.length ? connected.map(({ row, accounts }) => {
      const one = accounts.length === 1 ? accounts[0]! : null;
      return <Fragment key={row.id}>
        <div className="crew-connector">
          <ConnectorMark id={row.id} name={row.name} />
          <span className="crew-connector-name">{row.name}{one && <span>{accountLine(row, one.label)}</span>}</span>
          {accounts.some((account) => chosen.has(`${row.id}/${account.connectionId}`)) && roster.bots.length > 1 && <IconButton size={24}
            label={t("sharing.copyAccess.open", { app: row.name })} icon={<CopyPlus size={13} />} onClick={() => setCopying(row)} />}
          {one && <Switch checked={chosen.has(`${row.id}/${one.connectionId}`)} onChange={(event) => void toggle([`${row.id}/${one.connectionId}`], event.target.checked)} label={t("crew.profile.letUse", { bot: bot.name, connector: row.name })} />}
        </div>
        {accounts.length > 1 && accounts.map((account) => <div key={account.connectionId} className="crew-connector-account">
          <span className="min-w-0 flex-1 truncate">{account.label}</span>
          <Switch checked={chosen.has(`${row.id}/${account.connectionId}`)} onChange={(event) => void toggle([`${row.id}/${account.connectionId}`], event.target.checked)} label={t("shellui.profile.letUseAccount", { bot: bot.name, connector: row.name, account: account.label })} />
        </div>)}
      </Fragment>;
    }) : !needing.length && <p className="crew-bp-empty">{t("shellui.library.noApps")}</p>}
    {needing.map((row) => {
      const keys = Boolean(row.custom && (row.missingKeys?.length || row.keysRefused));
      return <div key={row.id} className="crew-connector" data-needs={row.id}>
        <ConnectorMark id={row.id} name={row.name} />
        <span className="crew-connector-name">{row.name}<span>{keys ? t("cred.needsKey") : signedOut(row) ? t("cred.needsSignIn") : ""}</span></span>
        {keys || row.custom ? <Button size="sm" onClick={() => openConnectorSettings(row.id)}>{keys ? t("cred.addKey") : t("cred.check", { name: row.name })}</Button>
          : <Button size="sm" variant="primary" disabled={fixing === row.id} aria-label={t("cred.reconnect", { name: row.name })} onClick={() => void reconnect(row)}>{fixing === row.id ? t("sharing.connect.waiting") : t("classic.settings.common.reconnect")}</Button>}
      </div>;
    })}
    <div className="mt-2"><Button size="sm" onClick={connectApp}>{t("sharing.apps.connectApp")}</Button></div>
    <ToolGrantList grants={grants} />
    {copying && <CopyAccess bot={bot} bots={roster.bots} connector={{ id: copying.id, name: copying.name }} close={() => setCopying(null)} done={() => changed()} />}
  </div>;
}

/** The channel panel's "..." menu: its work views on the Workspace, then editing and removing it. */
function channelMenuEntries(channel: CrewChannel, props: ProfileTabProps, shell: CrewShell): MenuEntry[] {
  const work = profilePages("channel", "work");
  return [
    ...work.length ? [{ kind: "heading" as const, id: "work-heading", label: t("shellui.work.heading") },
      ...work.map((entry): MenuEntry => ({ id: `work-${entry.id}`, label: entry.label, run: () => openWorkFor(entry, props) })),
      { kind: "separator" as const, id: "work-separator" }] : [],
    { id: "rename", label: t("shellui.menu.rename"), run: () => shell.edit(props.chat) },
    { kind: "separator", id: "delete-separator" },
    { id: "delete", label: t("shellui.menu.delete"), danger: true, run: () => shell.removeChannel(channel) },
  ];
}

/**
 * The right-hand panel for an open channel, about what it is doing: who is in it, its instructions on
 * one line, then Activity and Threads. Its configuration is behind the gear; its work views in the menu.
 */
export function ChannelProfile({ channel, bots, tab, setTab }: { channel: CrewChannel; bots: CrewBot[]; tab: string; setTab(tab: string): void }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const menu = useMenu();
  const chat = { kind: "channel" as const, id: channel.id };
  const props: ProfileTabProps = { chat, channel, view };
  const pages = profilePages("channel", "panel");
  const tabs = uniqueTabs(pages.map((entry) => ({ id: entry.id, label: entry.label })));
  const current = pages.find((entry) => entry.id === tab) ?? pages[0];
  const lead = bots.find((bot) => bot.id === channel.leadId);
  const members = [...(lead ? [lead] : []), ...channel.memberIds.flatMap((id) => bots.filter((bot) => bot.id === id))];
  useEffect(() => { menu.close(); }, [channel.id]);
  return <aside className="workspace-pane crew-bp" aria-label={t("crew.profile.channelLabel", { name: channel.name })}>
    {/* Who it is in one row (a 36px mark, name, member count), its gear and menu beside it; the tabs follow at once. */}
    <header className="crew-bp-hero">
      <ChannelAvatar size={36} />
      <div className="crew-bp-ident">
        <h2>{channel.name}</h2>
        <p className="crew-bp-model">{t("crew.profile.botCount", { count: members.length })}</p>
      </div>
      <div className="crew-bp-corner">
        <IconButton label={t("shellui.panel.settings")} icon={<Settings size={15} />} onClick={() => shell.openChannelSettings(channel.id)} />
        <IconButton label={t("shellui.profile.more")} icon={<MoreHorizontal size={15} />} aria-haspopup="menu" aria-expanded={!!menu.anchor}
          onClick={(event) => menu.toggle(event.currentTarget)} />
      </div>
    </header>
    {menu.anchor && <Menu label={t("crew.sidebar.actions", { name: channel.name })} anchor={menu.anchor} align="end" close={menu.close} entries={channelMenuEntries(channel, props, shell)} />}
    <section aria-label={t("crew.profile.members")} className="crew-cp-members">
      {members.map((bot) => <button key={bot.id} type="button" className="crew-bp-row" onClick={() => view.select({ kind: "bot", id: bot.id })}>
        <BotAvatar bot={bot} size={24} state={avatarState(view.activity({ kind: "bot", id: bot.id }))} />
        <span className="crew-bp-row-title">{bot.name}</span>
        <span className="crew-bp-row-meta">{bot.id === channel.leadId ? t("crew.profile.lead") : bot.role}</span>
      </button>)}
    </section>
    <section aria-label={t("crew.profile.channelInstructions")} className="crew-cp-instructions">
      <p className="crew-cp-line" title={channel.instructions || undefined}>{channel.instructions.trim() ? channel.instructions.replace(/\s+/g, " ") : <span className="text-muted">{t("teams.room.instructionsEmpty")}</span>}</p>
      <button type="button" className="crew-bp-link" aria-label={t("shellui.panel.editInstructions")} onClick={() => shell.openChannelSettings(channel.id, "instructions")}>{t("common.edit")}</button>
    </section>
    {current && <>
      <div className="crew-bp-tabs">
        <Tabs tabs={tabs} selected={current.id} onSelect={setTab} label={t("shellui.panel.sections", { name: channel.name })} idBase="crew-cp" />
      </div>
      <div id={tabPanelId("crew-cp", current.id)} role="tabpanel" aria-labelledby={tabId("crew-cp", current.id)} className="crew-bp-body">
        <Fragment key={current.id}>{current.render(props)}</Fragment>
      </div>
    </>}
  </aside>;
}
