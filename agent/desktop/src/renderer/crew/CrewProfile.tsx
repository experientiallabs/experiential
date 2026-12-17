import { useState } from "react";
import { FileText, Pencil, Trash2 } from "lucide-react";
import type { ConnectorId, ConnectorStatus, Conversation, CrewBot, CrewTeam, SkillRef } from "../../shared.js";
import { ConnectorMark } from "../components/Connectors.js";
import { SkillsPanel } from "../components/SkillsPanel.js";
import { BotAvatar, TeamAvatar } from "./Avatar.js";
import { useModelName } from "../components/ModelPicker.js";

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
  return <div className="workspace-pane crew-profile" aria-label={`${bot.name}'s profile`}>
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
  </div>;
}

export function TeamProfile({ team, bots, files, canRun, launch, openFile, edit, remove }: {
  team: CrewTeam; bots: CrewBot[]; files: { path: string }[]; canRun: boolean;
  launch: (skill: SkillRef) => void; openFile: (path: string) => void; edit: () => void; remove: () => void;
}) {
  const modelName = useModelName();
  const lead = bots.find((bot) => bot.id === team.leadId);
  const members = team.memberIds.flatMap((id) => bots.filter((bot) => bot.id === id));
  return <div className="workspace-pane crew-profile" aria-label={`${team.name} profile`}>
    <div className="flex flex-col items-center gap-2 pt-2 text-center">
      <TeamAvatar size={64} />
      <h2 className="text-[17px] font-semibold tracking-[-0.02em]">{team.name}</h2>
      <p className="-mt-1.5 text-xs text-muted">{members.length + 1} bots</p>
      <div className="mt-1 flex gap-2">
        <button className="button" onClick={edit}><Pencil size={13} />Edit</button>
        <button className="button" aria-label={`Remove ${team.name}`} onClick={remove}><Trash2 size={13} /></button>
      </div>
    </div>
    <section aria-label="Members">
      <h3>Members</h3>
      {[...(lead ? [lead] : []), ...members].map((bot) => <div key={bot.id} className="flex items-center gap-2.5 py-1.5">
        <BotAvatar bot={bot} size={28} />
        <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{bot.name}</span><span className="block truncate text-[11px] text-muted">{bot.role || modelName(bot.model)}</span></span>
        {bot.id === team.leadId && <span className="text-[11px] font-medium text-muted">Lead</span>}
      </div>)}
      <p className="mt-2 text-[11px] leading-5 text-muted">{lead?.name ?? "The lead"} answers here and hands work to teammates, who run at the same time on their own models with this chat's tools and connectors.</p>
    </section>
    <Skills conversationId={team.conversationId} canRun={canRun} launch={launch} />
    <Files files={files} openFile={openFile} />
  </div>;
}
