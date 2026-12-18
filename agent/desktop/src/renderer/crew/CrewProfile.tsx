import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ChevronDown, FileText, Pencil, Trash2 } from "lucide-react";
import type { ConnectorId, ConnectorStatus, Conversation, CrewBot, CrewChannel, CrewChat, SkillRef } from "../../shared.js";
import { ConnectorMark } from "../components/Connectors.js";
import { SkillsPanel } from "../components/SkillsPanel.js";
import { BotAvatar, ChannelAvatar } from "./Avatar.js";
import { ChatMenu } from "./ChatMenu.js";
import { useModelName } from "../components/ModelPicker.js";
import { onOpenProfileTab, profileTabs } from "./slots/profile-tabs.js";
import { useCrewView } from "./view.js";

const responderText = { lead: "The lead answers every message", mentioned: "A member you @mention answers; otherwise the lead", auto: "A member you @mention answers; otherwise whoever answered last" } as const;

/** The profile panel: About, then the tabs Crew features add for this kind of chat. */
function ProfileTabs({ chat, bot, channel, label, about }: { chat: CrewChat; bot?: CrewBot; channel?: CrewChannel; label: string; about: ReactNode }) {
  const view = useCrewView();
  const tabs = profileTabs.entries().filter((tab) => tab.appliesTo.includes(chat.kind));
  const [open, setOpen] = useState("about");
  useEffect(() => onOpenProfileTab((id) => {
    if (id === "about" || tabs.some((tab) => tab.id === id)) setOpen(id);
  }), [tabs]);
  const current = tabs.find((tab) => tab.id === open);
  const all = [{ id: "about", label: "About" }, ...tabs];
  const selectedId = current?.id ?? "about";
  const row = useRef<HTMLDivElement>(null);
  const measure = useRef<HTMLDivElement>(null);
  const [fit, setFit] = useState(all.length);
  const [more, setMore] = useState<{ x: number; y: number } | null>(null);
  const closeMore = useCallback(() => setMore(null), []);
  const labels = all.map((tab) => tab.label).join("\u0000");
  useLayoutEffect(() => {
    // Tabs that do not fit the panel's width go behind a More menu; the open tab always shows.
    const compute = () => {
      const width = row.current?.clientWidth ?? 0;
      const sizes = [...measure.current?.children ?? []].map((node) => (node as HTMLElement).offsetWidth + 4);
      const moreWidth = sizes.pop() ?? 56;
      const total = sizes.reduce((sum, size) => sum + size, 0);
      if (!width || total <= width) { setFit(sizes.length); return; }
      let used = moreWidth, count = 0;
      while (count < sizes.length && used + sizes[count]! <= width) used += sizes[count++]!;
      setFit(Math.max(1, count));
    };
    compute();
    const observer = new ResizeObserver(compute);
    if (row.current) observer.observe(row.current);
    return () => observer.disconnect();
  }, [labels]);
  const shownIds = new Set(all.slice(0, fit).map((tab) => tab.id));
  if (!shownIds.has(selectedId)) { shownIds.delete(all[fit - 1]?.id ?? ""); shownIds.add(selectedId); }
  const hiddenTabs = all.filter((tab) => !shownIds.has(tab.id));
  function choose(id: string) { setOpen(id); requestAnimationFrame(() => document.getElementById(`crew-tab-${id}`)?.focus()); }
  return <div className="workspace-pane crew-profile" aria-label={label}>
    {tabs.length > 0 && <div ref={row} className="crew-tabs" role="tablist" aria-label="Profile sections" onKeyDown={(event) => {
      // Arrows, Home and End move between every tab, hidden ones included.
      const at = all.findIndex((tab) => tab.id === selectedId);
      const next = event.key === "ArrowRight" ? at + 1 : event.key === "ArrowLeft" ? at - 1 : event.key === "Home" ? 0 : event.key === "End" ? all.length - 1 : null;
      if (next === null || !(event.target as HTMLElement).matches('[role="tab"]')) return;
      event.preventDefault();
      choose(all[(next + all.length) % all.length]!.id);
    }}>
      {all.filter((tab) => shownIds.has(tab.id)).map((tab) => {
        const selected = selectedId === tab.id;
        return <button key={tab.id} role="tab" id={`crew-tab-${tab.id}`} aria-selected={selected} tabIndex={selected ? 0 : -1}
          aria-controls="crew-profile-panel" onClick={() => setOpen(tab.id)}>{tab.label}</button>;
      })}
      {hiddenTabs.length > 0 && <button type="button" className="crew-tabs-more" aria-haspopup="menu" aria-expanded={more !== null} aria-label={`More sections: ${hiddenTabs.map((tab) => tab.label).join(", ")}`}
        onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMore(more ? null : { x: box.right - 180, y: box.bottom + 4 }); }}>
        More<ChevronDown size={13} aria-hidden="true" /></button>}
      <div ref={measure} className="crew-tabs-measure" aria-hidden="true">
        {all.map((tab) => <span key={tab.id}>{tab.label}</span>)}<span>More<ChevronDown size={13} /></span>
      </div>
    </div>}
    {more && <ChatMenu label="More sections" at={more} close={closeMore} actions={hiddenTabs.map((tab) => ({ id: tab.id, label: tab.label, run: () => choose(tab.id) }))} />}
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
  const chosen = new Set(conversation?.connectors?.map((choice) => choice.id) ?? []);
  async function toggle(id: ConnectorId, on: boolean) {
    const next = [...chosen].filter((entry) => entry !== id);
    try { await window.desktop.crew.setConnectors(bot.id, on ? [...next, id] : next); changed(); }
    catch (error) { changed((error as Error).message); }
  }
  return <section aria-label="Connectors">
    <h3>Connectors</h3>
    {rows.map((row) => {
      return <div className="crew-connector" key={row.id}>
        <ConnectorMark id={row.id} name={row.name} />
        <span className="flex-1">{row.name}{row.label && <span className="block text-[11px] text-muted">{row.label}</span>}</span>
        {row.connectionId
          ? <label className="flex items-center gap-1.5 text-xs"><input type="checkbox" checked={chosen.has(row.id)} onChange={(event) => void toggle(row.id, event.target.checked)} aria-label={`Let ${bot.name} use ${row.name}`} />Use</label>
          : <span className="text-[11px] text-muted">Connect in Settings</span>}
      </div>;
    })}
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
