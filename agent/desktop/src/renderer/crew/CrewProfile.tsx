import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ChevronDown, FileText, Pencil, Trash2 } from "lucide-react";
import type { ConnectorId, ConnectorStatus, Conversation, CrewBot, CrewChannel, CrewChat, SkillRef } from "../../shared.js";
import { openSettings } from "../components/SettingsDialog.js";
import { ConnectorMark } from "../components/Connectors.js";
import { ToolGrantList, useToolGrants } from "../components/ConnectorAccounts.js";
import { SkillsPanel } from "../components/SkillsPanel.js";
import { BotAvatar, ChannelAvatar } from "./Avatar.js";
import { ChatMenu } from "./ChatMenu.js";
import { useModelName } from "../components/ModelPicker.js";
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
  const all = [{ id: "about", label: t("crew.profile.about") }, ...tabs];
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
    {tabs.length > 0 && <div ref={row} className="crew-tabs" role="tablist" aria-label={t("crew.profile.sections")} onKeyDown={(event) => {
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
      {hiddenTabs.length > 0 && <button type="button" className="crew-tabs-more" aria-haspopup="menu" aria-expanded={more !== null} aria-label={t("shellui.profile.moreSectionsList", { sections: hiddenTabs.map((tab) => tab.label).join(", ") })}
        onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMore(more ? null : { x: box.right - 180, y: box.bottom + 4 }); }}>
        {t("shellui.profile.more")}<ChevronDown size={13} aria-hidden="true" /></button>}
      <div ref={measure} className="crew-tabs-measure" aria-hidden="true">
        {all.map((tab) => <span key={tab.id}>{tab.label}</span>)}<span>{t("shellui.profile.more")}<ChevronDown size={13} /></span>
      </div>
    </div>}
    {more && <ChatMenu label={t("shellui.profile.moreSections")} at={more} close={closeMore} actions={hiddenTabs.map((tab) => ({ id: tab.id, label: tab.label, run: () => choose(tab.id) }))} />}
    <div id="crew-profile-panel" role={tabs.length ? "tabpanel" : undefined} aria-labelledby={tabs.length ? `crew-tab-${current?.id ?? "about"}` : undefined} className="crew-profile">
      {current ? <Fragment key={current.id}>{current.render({ chat, bot, channel, view })}</Fragment> : about}
    </div>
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

/** The connectors a bot may use, each with a Use switch. */
export function Connectors({ bot, conversation, rows, changed }: { bot: CrewBot; conversation: Conversation | undefined; rows: ConnectorStatus[]; changed: (problem?: string) => void }) {
  const t = useT();
  // One key per chosen account, so a bot can use one account of an app and not another.
  const chosen = new Set(conversation?.connectors?.map((choice) => `${choice.id}/${choice.connectionId}`) ?? []);
  const grants = useToolGrants({ conversationId: bot.conversationId });
  async function toggle(keys: string[], on: boolean) {
    const next = [...chosen].filter((entry) => !keys.includes(entry));
    try { await window.desktop.crew.setConnectors(bot.id, on ? [...next, ...keys] : next); changed(); }
    catch (error) { changed((error as Error).message); }
  }
  return <section aria-label={t("crew.profile.connectors")}>
    <h3>{t("crew.profile.connectors")}</h3>
    {rows.map((row) => {
      const accounts = (row.accounts ?? []).filter((account) => !account.signedOut);
      const one = accounts.length === 1 ? accounts[0]! : null;
      return <Fragment key={row.id}>
        <div className="crew-connector">
          <ConnectorMark id={row.id} name={row.name} />
          <span className="flex-1">{row.name}{one && <span className="block text-[11px] text-muted">{one.label}</span>}</span>
          {one ? <label className="flex items-center gap-1.5 text-xs"><input type="checkbox" checked={chosen.has(`${row.id}/${one.connectionId}`)} onChange={(event) => void toggle([`${row.id}/${one.connectionId}`], event.target.checked)} aria-label={t("crew.profile.letUse", { bot: bot.name, connector: row.name })} />{t("crew.profile.use")}</label>
            : !accounts.length && <span className="text-[11px] text-muted">{row.enabled === false ? t("shellui.profile.offInSettings") : row.accounts?.length ? t("shellui.profile.signedOut") : <button type="button" className="underline" onClick={() => openSettings("connectors")}>{t("crew.profile.connectInSettings")}</button>}</span>}
        </div>
        {accounts.length > 1 && accounts.map((account) => <label key={account.connectionId} className="crew-connector-account">
          <span className="min-w-0 flex-1 truncate">{account.label}</span>
          <input type="checkbox" checked={chosen.has(`${row.id}/${account.connectionId}`)} onChange={(event) => void toggle([`${row.id}/${account.connectionId}`], event.target.checked)} aria-label={t("shellui.profile.letUseAccount", { bot: bot.name, connector: row.name, account: account.label })} />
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
  const t = useT();
  const modelName = useModelName();
  return <ProfileTabs chat={{ kind: "bot", id: bot.id }} bot={bot} label={t("crew.profile.botLabel", { name: bot.name })} about={<>
    <div className="flex flex-col items-center gap-2 pt-2 text-center">
      <BotAvatar bot={bot} size={64} />
      <h2 className="text-[17px] font-semibold tracking-[-0.02em]">{bot.name}</h2>
      {bot.role && <p className="-mt-1.5 text-xs text-muted">{bot.role}</p>}
      <p className="text-[11px] text-muted" title={bot.model}>{modelName(bot.model)}</p>
      <div className="mt-1 flex gap-2">
        <button className="button" onClick={edit}><Pencil size={13} />{t("common.edit")}</button>
        <button className="button" aria-label={t("crew.profile.removeNamed", { name: bot.name })} onClick={remove}><Trash2 size={13} /></button>
      </div>
    </div>
    <section aria-label={t("crew.profile.personality")}><h3>{t("crew.profile.personality")}</h3><p className="crew-profile-personality">{bot.personality || t("crew.profile.noPersonality")}</p></section>
    <Connectors bot={bot} conversation={conversation} rows={connectors} changed={changed} />
    <Skills conversationId={bot.conversationId} canRun={canRun} launch={launch} />
    <Files files={files} openFile={openFile} />
  </>} />;
}

export function ChannelProfile({ channel, bots, files, canRun, launch, openFile, edit, remove }: {
  channel: CrewChannel; bots: CrewBot[]; files: { path: string }[]; canRun: boolean;
  launch: (skill: SkillRef) => void; openFile: (path: string) => void; edit: () => void; remove: () => void;
}) {
  const t = useT();
  const modelName = useModelName();
  const lead = bots.find((bot) => bot.id === channel.leadId);
  const members = channel.memberIds.flatMap((id) => bots.filter((bot) => bot.id === id));
  return <ProfileTabs chat={{ kind: "channel", id: channel.id }} channel={channel} label={t("crew.profile.channelLabel", { name: channel.name })} about={<>
    <div className="flex flex-col items-center gap-2 pt-2 text-center">
      <ChannelAvatar size={64} />
      <h2 className="text-[17px] font-semibold tracking-[-0.02em]">{channel.name}</h2>
      <p className="-mt-1.5 text-xs text-muted">{t("crew.profile.botCount", { count: members.length + 1 })}</p>
      <div className="mt-1 flex gap-2">
        <button className="button" onClick={edit}><Pencil size={13} />{t("common.edit")}</button>
        <button className="button" aria-label={t("crew.profile.removeNamed", { name: channel.name })} onClick={remove}><Trash2 size={13} /></button>
      </div>
    </div>
    {channel.instructions && <section aria-label={t("crew.profile.channelInstructions")}><h3>{t("crew.profile.instructions")}</h3><p className="crew-profile-personality">{channel.instructions}</p></section>}
    <section aria-label={t("crew.profile.members")}>
      <h3>{t("crew.profile.members")}</h3>
      {[...(lead ? [lead] : []), ...members].map((bot) => <div key={bot.id} className="flex items-center gap-2.5 py-1.5">
        <BotAvatar bot={bot} size={28} />
        <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{bot.name}</span><span className="block truncate text-[11px] text-muted">{bot.role || modelName(bot.model)}</span></span>
        {bot.id === channel.leadId && <span className="text-[11px] font-medium text-muted">{t("crew.profile.lead")}</span>}
      </div>)}
      <p className="mt-2 text-[11px] leading-5 text-muted">{t("crew.profile.membersNote", { responder: t(responderText[channel.responder]), lead: lead?.name ?? t("crew.app.theLead") })}</p>
    </section>
    <section aria-label={t("crew.profile.turnLimit")}><TurnLimit conversationId={channel.conversationId} /></section>
    <section aria-label={t("crew.profile.folder")}><h3>{t("crew.profile.folder")}</h3><p className="truncate text-xs text-muted" title={channel.folder.kind === "project" ? channel.folder.path : undefined}>
      {channel.folder.kind === "project" ? channel.folder.path : t("crew.privateFolder")}</p></section>
    <Skills conversationId={channel.conversationId} canRun={canRun} launch={launch} />
    <Files files={files} openFile={openFile} />
  </>} />;
}
