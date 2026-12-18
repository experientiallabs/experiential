import { Fragment, useState, type ReactNode } from "react";
import { FileText, Pencil, Trash2 } from "lucide-react";
import type { ConnectorStatus, Conversation, CrewBot, CrewChannel, CrewChat, SkillRef } from "../../shared.js";
import { openSettings } from "../components/SettingsDialog.js";
import { ConnectorMark } from "../components/Connectors.js";
import { ToolGrantList, useToolGrants } from "../components/ConnectorAccounts.js";
import { SkillsPanel } from "../components/SkillsPanel.js";
import { BotAvatar, ChannelAvatar } from "./Avatar.js";
import { useModelName } from "../components/ModelPicker.js";
import { profileTabs } from "./slots/profile-tabs.js";
import { useCrewView } from "./view.js";

const responderText = { lead: "The lead answers every message", mentioned: "A member you @mention answers; otherwise the lead", auto: "A member you @mention answers; otherwise whoever answered last" } as const;

/** The profile panel: About, then the tabs Crew features add for this kind of chat. */
function ProfileTabs({ chat, bot, channel, label, about }: { chat: CrewChat; bot?: CrewBot; channel?: CrewChannel; label: string; about: ReactNode }) {
  const view = useCrewView();
  const tabs = profileTabs.entries().filter((tab) => tab.appliesTo.includes(chat.kind));
  const [open, setOpen] = useState("about");
  const current = tabs.find((tab) => tab.id === open);
  return <div className="workspace-pane crew-profile" aria-label={label}>
    {tabs.length > 0 && <div className="crew-tabs" role="tablist" aria-label="Profile sections">
      {[{ id: "about", label: "About" }, ...tabs].map((tab) => <button key={tab.id} role="tab" id={`crew-tab-${tab.id}`} aria-selected={(current?.id ?? "about") === tab.id}
        aria-controls="crew-profile-panel" onClick={() => setOpen(tab.id)}>{tab.label}</button>)}
    </div>}
    <div id="crew-profile-panel" role={tabs.length ? "tabpanel" : undefined} aria-labelledby={tabs.length ? `crew-tab-${current?.id ?? "about"}` : undefined} className="crew-profile">
      {current ? <Fragment key={current.id}>{current.render({ chat, bot, channel, view })}</Fragment> : about}
    </div>
  </div>;
}

function Skills({ conversationId, canRun, launch }: { conversationId: string; canRun: boolean; launch: (skill: SkillRef) => void }) {
  const [managing, setManaging] = useState(false);
  return <section aria-label="Skills">
    <div className="flex items-center"><h3>Skills</h3><button className="skill-manage ml-auto" aria-haspopup="dialog" aria-label="Manage skills" onClick={() => setManaging(true)}>Manage</button></div>
    <SkillsPanel key={conversationId} id={conversationId} canRun={canRun} launch={launch} managing={managing} closeManager={() => setManaging(false)} />
  </section>;
}

function Files({ files, openFile }: { files: { path: string }[]; openFile: (path: string) => void }) {
  return <section aria-label="Files">
    <h3>Files</h3>
    {files.length ? files.map((file) => <button className="file-item" key={file.path} title={file.path} onClick={() => openFile(file.path)}><FileText size={14} className="shrink-0 text-muted" /><span className="truncate">{file.path}</span></button>)
      : <p className="text-xs leading-5 text-muted">Files the bot writes appear here.</p>}
  </section>;
}

function Connectors({ bot, conversation, rows, changed }: { bot: CrewBot; conversation: Conversation | undefined; rows: ConnectorStatus[]; changed: (problem?: string) => void }) {
  // One key per chosen account, so a bot can use one account of an app and not another.
  const chosen = new Set(conversation?.connectors?.map((choice) => `${choice.id}/${choice.connectionId}`) ?? []);
  const grants = useToolGrants({ conversationId: bot.conversationId });
  async function toggle(keys: string[], on: boolean) {
    const next = [...chosen].filter((entry) => !keys.includes(entry));
    try { await window.desktop.crew.setConnectors(bot.id, on ? [...next, ...keys] : next); changed(); }
    catch (error) { changed((error as Error).message); }
  }
  return <section aria-label="Connectors">
    <h3>Connectors</h3>
    {rows.map((row) => {
      const accounts = (row.accounts ?? []).filter((account) => !account.signedOut);
      const one = accounts.length === 1 ? accounts[0]! : null;
      return <Fragment key={row.id}>
        <div className="crew-connector">
          <ConnectorMark id={row.id} name={row.name} />
          <span className="flex-1">{row.name}{one && <span className="block text-[11px] text-muted">{one.label}</span>}</span>
          {one ? <label className="flex items-center gap-1.5 text-xs"><input type="checkbox" checked={chosen.has(`${row.id}/${one.connectionId}`)} onChange={(event) => void toggle([`${row.id}/${one.connectionId}`], event.target.checked)} aria-label={`Let ${bot.name} use ${row.name}`} />Use</label>
            : !accounts.length && <span className="text-[11px] text-muted">{row.enabled === false ? "Off in Settings" : row.accounts?.length ? "Signed out" : <button type="button" className="underline" onClick={() => openSettings("connectors")}>Connect in Settings</button>}</span>}
        </div>
        {accounts.length > 1 && accounts.map((account) => <label key={account.connectionId} className="crew-connector-account">
          <span className="min-w-0 flex-1 truncate">{account.label}</span>
          <input type="checkbox" checked={chosen.has(`${row.id}/${account.connectionId}`)} onChange={(event) => void toggle([`${row.id}/${account.connectionId}`], event.target.checked)} aria-label={`Let ${bot.name} use ${row.name} (${account.label})`} />
        </label>)}
      </Fragment>;
    })}
    <ToolGrantList grants={grants} />
  </section>;
}

export function BotProfile({ bot, conversation, connectors, files, canRun, launch, openFile, edit, remove, changed }: {
  bot: CrewBot; conversation: Conversation | undefined; connectors: ConnectorStatus[]; files: { path: string }[];
  canRun: boolean; launch: (skill: SkillRef) => void; openFile: (path: string) => void;
  edit: () => void; remove: () => void; changed: (problem?: string) => void;
}) {
  const modelName = useModelName();
  return <ProfileTabs chat={{ kind: "bot", id: bot.id }} bot={bot} label={`${bot.name}'s profile`} about={<>
    <div className="flex flex-col items-center gap-2 pt-2 text-center">
      <BotAvatar bot={bot} size={64} />
      <h2 className="text-[17px] font-semibold tracking-[-0.02em]">{bot.name}</h2>
      {bot.role && <p className="-mt-1.5 text-xs text-muted">{bot.role}</p>}
      <p className="text-[11px] text-muted" title={bot.model}>{modelName(bot.model)}</p>
      <div className="mt-1 flex gap-2">
        <button className="button" onClick={edit}><Pencil size={13} />Edit</button>
        <button className="button" aria-label={`Remove ${bot.name}`} onClick={remove}><Trash2 size={13} /></button>
      </div>
    </div>
    <section aria-label="Personality"><h3>Personality</h3><p className="crew-profile-personality">{bot.personality || "No standing instructions yet."}</p></section>
    <Connectors bot={bot} conversation={conversation} rows={connectors} changed={changed} />
    <Skills conversationId={bot.conversationId} canRun={canRun} launch={launch} />
    <Files files={files} openFile={openFile} />
  </>} />;
}

export function ChannelProfile({ channel, bots, files, canRun, launch, openFile, edit, remove }: {
  channel: CrewChannel; bots: CrewBot[]; files: { path: string }[]; canRun: boolean;
  launch: (skill: SkillRef) => void; openFile: (path: string) => void; edit: () => void; remove: () => void;
}) {
  const modelName = useModelName();
  const lead = bots.find((bot) => bot.id === channel.leadId);
  const members = channel.memberIds.flatMap((id) => bots.filter((bot) => bot.id === id));
  return <ProfileTabs chat={{ kind: "channel", id: channel.id }} channel={channel} label={`${channel.name} profile`} about={<>
    <div className="flex flex-col items-center gap-2 pt-2 text-center">
      <ChannelAvatar size={64} />
      <h2 className="text-[17px] font-semibold tracking-[-0.02em]">{channel.name}</h2>
      <p className="-mt-1.5 text-xs text-muted">{members.length + 1} bots</p>
      <div className="mt-1 flex gap-2">
        <button className="button" onClick={edit}><Pencil size={13} />Edit</button>
        <button className="button" aria-label={`Remove ${channel.name}`} onClick={remove}><Trash2 size={13} /></button>
      </div>
    </div>
    {channel.instructions && <section aria-label="Channel instructions"><h3>Instructions</h3><p className="crew-profile-personality">{channel.instructions}</p></section>}
    <section aria-label="Members">
      <h3>Members</h3>
      {[...(lead ? [lead] : []), ...members].map((bot) => <div key={bot.id} className="flex items-center gap-2.5 py-1.5">
        <BotAvatar bot={bot} size={28} />
        <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{bot.name}</span><span className="block truncate text-[11px] text-muted">{bot.role || modelName(bot.model)}</span></span>
        {bot.id === channel.leadId && <span className="text-[11px] font-medium text-muted">Lead</span>}
      </div>)}
      <p className="mt-2 text-[11px] leading-5 text-muted">{responderText[channel.responder]}. {lead?.name ?? "The lead"} hands work to teammates, who run at the same time on their own models with this chat's tools and connectors.</p>
    </section>
    <section aria-label="Folder"><h3>Folder</h3><p className="truncate text-xs text-muted" title={channel.folder.kind === "project" ? channel.folder.path : undefined}>
      {channel.folder.kind === "project" ? channel.folder.path : "A private folder of the app"}</p></section>
    <Skills conversationId={channel.conversationId} canRun={canRun} launch={launch} />
    <Files files={files} openFile={openFile} />
  </>} />;
}
