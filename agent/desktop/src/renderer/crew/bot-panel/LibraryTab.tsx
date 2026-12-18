import { useState, type ReactNode } from "react";
import { FileText } from "lucide-react";
import type { ConnectorStatus, Conversation, CrewBot, SkillRef } from "../../../shared.js";
import { Connectors, Skills } from "../CrewProfile.js";

const SHOWN = 20;

/**
 * The bot's files, then its skills and connectors. A files feature's Library (`children`: every
 * conversation's files, previews and team files) takes the place of the plain list of this chat's
 * files (`files` null).
 */
export function LibraryTab({ bot, conversation, connectors, files, canRun, launch, openFile, changed, children }: {
  bot: CrewBot; conversation: Conversation | undefined; connectors: ConnectorStatus[]; files: { path: string }[] | null;
  canRun: boolean; launch: (skill: SkillRef) => void; openFile: (path: string) => void; changed: (problem?: string) => void; children?: ReactNode;
}) {
  const [all, setAll] = useState(false);
  const shown = !files ? [] : all ? files : files.slice(0, SHOWN);
  return <div className="crew-bp-stack">
    {!files ? <section aria-label="Files">{children}</section> : <section aria-label="Files">
      <h3>Files</h3>
      {files.length ? <>
        {shown.map((file) => <button type="button" className="file-item" key={file.path} title={file.path} onClick={() => openFile(file.path)}>
          <FileText size={14} className="shrink-0 text-muted" /><span className="truncate">{file.path}</span></button>)}
        {files.length > SHOWN && <button type="button" className="crew-bp-toggle" aria-expanded={all} onClick={() => setAll((value) => !value)}>
          {all ? "Show fewer" : `Show all (${files.length})`}</button>}
      </> : <p className="crew-bp-empty">Files {bot.name} makes show up here.</p>}
    </section>}
    <Skills conversationId={bot.conversationId} canRun={canRun} launch={launch} />
    <Connectors bot={bot} conversation={conversation} rows={connectors} changed={changed} />
  </div>;
}
