import { Fragment, useEffect, useState, type ReactNode } from "react";
import { FileText, MoreHorizontal, Settings } from "lucide-react";
import type { ConnectorId, ConnectorStatus, Conversation, CrewBot, CrewChannel, CrewChat, SkillRef } from "../../shared.js";
import { openSettings } from "../components/SettingsDialog.js";
import { ConnectorMark } from "../components/Connectors.js";
import { ToolGrantList, useToolGrants } from "../components/ConnectorAccounts.js";
import { SkillsPanel } from "../components/SkillsPanel.js";
import { BotAvatar, ChannelAvatar } from "./Avatar.js";
import { uniqueTabs } from "./TabRow.js";
import { ChatMenu } from "./ChatMenu.js";
import { IconButton, ModelName, Switch, tabPanelId, Tabs } from "../ui/index.js";
import { tabId } from "../ui/Tabs.js";
import { onOpenProfileTab, profileTabs } from "./slots/profile-tabs.js";
import { useCrewView } from "./view.js";
import { useT } from "./locales/use-locale.js";
import { TurnLimit } from "./channel/TurnSettings.js";

const responderText = { lead: "crew.profile.responder.lead", everyone: "crew.profile.responder.everyone", mentioned: "crew.profile.responder.mentioned", auto: "crew.profile.responder.auto" } as const;

/** The profile panel: About, then the tabs Crew features add for this kind of chat. */
function ProfileTabs({ chat, bot, channel, label, about }: { chat: CrewChat; bot?: CrewBot; channel?: CrewChannel; label: string; about: ReactNode }) {
  const t = useT();
  const view = useCrewView();
  const tabs = profileTabs.entries().filter((tab) => tab.appliesTo.includes(chat.kind));
  // The last tab opened for this bot or channel comes back with it.
  const remembered = `crew-tab:${chat.kind}:${chat.id}`;
  const [open, setOpenState] = useState(() => { try { return localStorage.getItem(remembered) ?? "about"; } catch { return "about"; } });
  const setOpen = (id: string) => { setOpenState(id); try { localStorage.setItem(remembered, id); } catch { /* Not remembered. */ } };
  useEffect(() => onOpenProfileTab((id) => {
    if (id === "about" || tabs.some((tab) => tab.id === id)) setOpen(id);
  }), [tabs]);
  const current = tabs.find((tab) => tab.id === open);
  const all = uniqueTabs([{ id: "about", label: t("crew.profile.about") }, ...tabs]);
  const selectedId = current?.id ?? "about";
  return <div className="workspace-pane crew-profile" aria-label={label}>
    {tabs.length > 0 && <div className="crew-profile-tabs"><Tabs tabs={all} selected={selectedId} onSelect={setOpen} label={t("crew.profile.sections")} idBase="crew-profile" /></div>}
    <div id={tabs.length ? tabPanelId("crew-profile", selectedId) : undefined} role={tabs.length ? "tabpanel" : undefined} aria-labelledby={tabs.length ? tabId("crew-profile", selectedId) : undefined} className="crew-profile">
      {current ? <Fragment key={current.id}>{current.render({ chat, bot, channel, view })}</Fragment> : about}
    </div>
  </div>;
}

/** The profile's top-right pair: Edit (gear) and a menu holding Delete, never a bordered trash button. */
function ProfileCorner({ name, edit, remove }: { name: string; edit(): void; remove(): void }) {
  const t = useT();
  const [menu, setMenu] = useState<{ left: number; top: number; right: number; bottom: number } | null>(null);
  return <div className="crew-bp-corner">
    <IconButton label={t("common.edit")} icon={<Settings size={15} />} onClick={edit} />
    <IconButton label={t("shellui.profile.more")} icon={<MoreHorizontal size={15} />} aria-haspopup="menu" aria-expanded={!!menu}
      onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu(menu ? null : { left: box.left, top: box.top, right: box.right, bottom: box.bottom }); }} />
    {menu && <ChatMenu label={t("crew.sidebar.actions", { name })} at={menu} align="end" close={() => setMenu(null)}
      actions={[{ id: "delete", label: t("crew.profile.removeNamed", { name }), danger: true, run: remove }]} />}
  </div>;
}

/** A chat's skills with Manage. */
export function Skills({ conversationId, canRun, launch }: { conversationId: string; canRun: boolean; launch: (skill: SkillRef) => void }) {
  const t = useT();
  const [managing, setManaging] = useState(false);
  return <section aria-label={t("crew.profile.skills")}>
    <div className="flex items-center"><h3>{t("crew.profile.skills")}</h3><button className="skill-manage ml-auto" aria-haspopup="dialog" aria-label={t("crew.profile.manageSkills")} onClick={() => setManaging(true)}>{t("crew.profile.manage")}</button></div>
    <SkillsPanel key={conversationId} id={conversationId} canRun={canRun} launch={launch} managing={managing} closeManager={() => setManaging(false)} />
  </section>;
}

function Files({ files, openFile }: { files: { path: string }[]; openFile: (path: string) => void }) {
  const t = useT();
  return <section aria-label={t("crew.profile.files")}>
    <h3>{t("crew.profile.files")}</h3>
    {files.length ? files.map((file) => <button className="file-item" key={file.path} title={file.path} onClick={() => openFile(file.path)}><FileText size={14} className="shrink-0 text-muted" /><span className="truncate">{file.path}</span></button>)
      : <p className="text-xs leading-5 text-muted">{t("crew.profile.noFiles")}</p>}
  </section>;
}

/** The connected apps a bot may use, each with a Use switch; apps not connected stay in Settings. */
export function Connectors({ bot, conversation, rows, changed }: { bot: CrewBot; conversation: Conversation | undefined; rows: ConnectorStatus[]; changed: (problem?: string) => void }) {
  const t = useT();
  // One key per chosen account, so a bot can use one account of an app and not another.
  const chosen = new Set(conversation?.connectors?.map((choice) => `${choice.id}/${choice.connectionId}`) ?? []);
  const grants = useToolGrants({ conversationId: bot.conversationId });
  const connected = rows.flatMap((row) => {
    const accounts = row.enabled === false ? [] : (row.accounts ?? []).filter((account) => !account.signedOut);
    return accounts.length ? [{ row, accounts }] : [];
  });
  async function toggle(keys: string[], on: boolean) {
    const next = [...chosen].filter((entry) => !keys.includes(entry));
    try { await window.desktop.crew.setConnectors(bot.id, on ? [...next, ...keys] : next); changed(); }
    catch (error) { changed((error as Error).message); }
  }
  return <section aria-label={t("crew.profile.connectors")}>
    <h3>{t("crew.profile.connectors")}</h3>
    {connected.length ? connected.map(({ row, accounts }) => {
      const one = accounts.length === 1 ? accounts[0]! : null;
      return <Fragment key={row.id}>
        <div className="crew-connector">
          <ConnectorMark id={row.id} name={row.name} />
          <span className="crew-connector-name">{row.name}{one && <span>{one.label}</span>}</span>
          {one && <Switch checked={chosen.has(`${row.id}/${one.connectionId}`)} onChange={(event) => void toggle([`${row.id}/${one.connectionId}`], event.target.checked)} label={t("crew.profile.letUse", { bot: bot.name, connector: row.name })} />}
        </div>
        {accounts.length > 1 && accounts.map((account) => <div key={account.connectionId} className="crew-connector-account">
          <span className="min-w-0 flex-1 truncate">{account.label}</span>
          <Switch checked={chosen.has(`${row.id}/${account.connectionId}`)} onChange={(event) => void toggle([`${row.id}/${account.connectionId}`], event.target.checked)} label={t("shellui.profile.letUseAccount", { bot: bot.name, connector: row.name, account: account.label })} />
        </div>)}
      </Fragment>;
    }) : <p className="crew-bp-empty">{t("shellui.library.noApps")} <button type="button" className="crew-bp-inline-link" onClick={() => openSettings("connectors")}>{t("shellui.library.connectApps")}</button></p>}
    <ToolGrantList grants={grants} />
  </section>;
}

export function ChannelProfile({ channel, bots, files, canRun, launch, openFile, edit, remove }: {
  channel: CrewChannel; bots: CrewBot[]; files: { path: string }[]; canRun: boolean;
  launch: (skill: SkillRef) => void; openFile: (path: string) => void; edit: () => void; remove: () => void;
}) {
  const t = useT();
  const lead = bots.find((bot) => bot.id === channel.leadId);
  const members = channel.memberIds.flatMap((id) => bots.filter((bot) => bot.id === id));
  return <ProfileTabs chat={{ kind: "channel", id: channel.id }} channel={channel} label={t("crew.profile.channelLabel", { name: channel.name })} about={<>
    <ProfileCorner name={channel.name} edit={edit} remove={remove} />
    <div className="flex flex-col items-center gap-1 pt-2 text-center">
      <ChannelAvatar size={64} />
      <h2 className="mt-1 text-[17px] font-semibold tracking-[-0.02em]">{channel.name}</h2>
      <p className="text-meta text-muted">{t("crew.profile.botCount", { count: members.length + 1 })}</p>
    </div>
    {channel.instructions && <section aria-label={t("crew.profile.channelInstructions")}><h3>{t("crew.profile.instructions")}</h3><p className="crew-profile-personality">{channel.instructions}</p></section>}
    <section aria-label={t("crew.profile.members")}>
      <h3>{t("crew.profile.members")}</h3>
      {[...(lead ? [lead] : []), ...members].map((bot) => <div key={bot.id} className="flex items-center gap-2.5 py-1.5">
        <BotAvatar bot={bot} size={32} />
        <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{bot.name}</span><span className="block truncate text-meta text-muted">{bot.role || <ModelName id={bot.model} />}</span></span>
        {bot.id === channel.leadId && <span className="text-meta text-muted">{t("crew.profile.lead")}</span>}
      </div>)}
      <p className="mt-2 text-meta text-muted">{t(responderText[channel.responder])}</p>
    </section>
    <section aria-label={t("crew.profile.turnLimit")}><TurnLimit conversationId={channel.conversationId} /></section>
    <section aria-label={t("crew.profile.folder")}><h3>{t("crew.profile.folder")}</h3><p className="truncate text-xs text-muted" title={channel.folder.kind === "project" ? channel.folder.path : undefined}>
      {channel.folder.kind === "project" ? channel.folder.path : t("crew.privateFolder")}</p></section>
    <Skills conversationId={channel.conversationId} canRun={canRun} launch={launch} />
    <Files files={files} openFile={openFile} />
  </>} />;
}
