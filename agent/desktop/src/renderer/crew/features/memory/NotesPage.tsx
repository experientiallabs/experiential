import { ChevronLeft } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import type { MemoryFileInfo } from "../../../../main/crew-features/memory.js";
import type { MemoryOwner } from "./api.js";
import { MemoryEditor } from "./MemoryEditor.js";
import { useT } from "../../locales/use-locale.js";

/**
 * Edit as text: one page with every note file a bot loads or reads on demand (this conversation's
 * notes, MEMORY.md as "Everywhere", each topic), each saving itself as the person types.
 */
export function NotesPage({ bot, topics, back }: { bot: CrewBot; topics: readonly MemoryFileInfo[]; back: () => void }) {
  const t = useT();
  const owner: MemoryOwner = { kind: "bot", id: bot.id };
  return <div className="memory-tab memory-notes-page">
    <div className="memory-editor-head">
      <button type="button" className="memory-back" onClick={back} aria-label={t("knowledge.memory.backToMemory")}><ChevronLeft size={14} />{t("common.back")}</button>
      <h3 className="memory-editor-title">{t("knowledge.memory.editAsText")}</h3>
    </div>
    <MemoryEditor owner={owner} path={`threads/${bot.conversationId}.md`} title={t("knowledge.memory.thisConversation")} placeholder={t("knowledge.memory.threadPlaceholder")} autosave rows={4} />
    <MemoryEditor owner={owner} path="MEMORY.md" title={t("mem2.memory.everywhere")} placeholder={t("knowledge.memory.memoryEmptyText")} autosave rows={8} />
    {topics.map((topic) => <MemoryEditor key={topic.path} owner={owner} path={topic.path} title={t("knowledge.memory.topicTitle", { name: topic.name })} placeholder={t("knowledge.memory.writeNote")} autosave rows={4} />)}
  </div>;
}
