import { BookmarkPlus, FileDown, SquareKanban } from "lucide-react";
import type { FilesApi } from "../../../../main/crew-features/files-types.js";
import { requestChat } from "../../chat/commands-bus.js";
import { t } from "../../locales/use-locale.js";
import { messageMenuItems } from "../../slots/message-menu.js";
import type { MessageMenuProps } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { memoryApi, type MemoryOwner } from "../memory/api.js";
import { openKnowledgeDialog } from "./dialogs.js";

const files = crewFeature<FilesApi>("files");
/** Memory notes are one line; a long reply keeps its start. */
const MEMORY_CHARS = 1000;

/** Where "Save to memory" writes: the channel's team memory, or the bot's own. */
function memoryTarget({ chat, view, speaker }: MessageMenuProps): { owner: MemoryOwner; name: string; team: boolean } | null {
  if (chat.kind === "channel") return view.channel ? { owner: { kind: "channel", id: chat.id }, name: view.channel.name, team: true } : null;
  const bot = view.bot ?? speaker;
  return bot ? { owner: { kind: "bot", id: bot.id }, name: bot.name, team: false } : null;
}

/** A file name from a message's first words: "weekly-numbers.md". */
export function fileNameOf(text: string, at = new Date()): string {
  const words = text.replace(/[#*_`>[\]()]/g, " ").trim().split(/\s+/).slice(0, 6).join("-").toLowerCase().replace(/[^a-z0-9-]/g, "").replace(/-+/g, "-").replace(/^-|-$/g, "");
  const day = `${at.getFullYear()}-${String(at.getMonth() + 1).padStart(2, "0")}-${String(at.getDate()).padStart(2, "0")}`;
  return `${(words || "reply").slice(0, 48)}-${day}.md`;
}

messageMenuItems.register({
  id: "memory-save", order: 40,
  label: (props) => { const target = memoryTarget(props); return target?.team ? t("knowledge.menu.saveTeamMemory") : t("knowledge.menu.saveMemory", { name: target?.name ?? "" }); },
  icon: <BookmarkPlus size={15} />,
  hidden: (props) => !props.text.trim() || props.running || !memoryTarget(props),
  run: async (props) => {
    const target = memoryTarget(props)!;
    const note = props.text.replace(/\s+/g, " ").trim().slice(0, MEMORY_CHARS);
    await memoryApi.add(target.owner, note);
    const change = (await memoryApi.journal(target.owner))[0];
    requestChat({ type: "toast", text: t(target.team ? "knowledge.toast.savedTeamMemory" : "knowledge.toast.savedMemory", { name: target.name }),
      undo: change ? () => void memoryApi.undo(target.owner, change.id).catch((error: Error) => props.view.report(error.message)) : undefined });
  },
});

messageMenuItems.register({
  id: "board-new-work", order: 50, appliesTo: ["bot", "user"],
  label: () => t("knowledge.menu.newWork"),
  hint: () => t("knowledge.menu.newWorkHint"),
  icon: <SquareKanban size={15} />,
  hidden: (props) => !props.text.trim() || props.running,
  run: (props) => openKnowledgeDialog({ kind: "work", text: props.text.trim(), channelId: props.chat.kind === "channel" ? props.chat.id : null,
    speakerId: props.side === "bot" ? props.speaker?.id ?? null : null }),
});

messageMenuItems.register({
  id: "files-save", order: 60, appliesTo: ["bot"],
  label: () => t("knowledge.menu.saveFile"),
  icon: <FileDown size={15} />,
  hidden: (props) => !props.text.trim() || props.running,
  run: async (props) => {
    const path = await files.uploadBytes("", fileNameOf(props.text), new TextEncoder().encode(`${props.text.trim()}\n`));
    requestChat({ type: "toast", text: t("knowledge.toast.savedFile", { name: path.split("/").at(-1) ?? path }),
      undo: () => void files.remove(path).catch((error: Error) => props.view.report(error.message)) });
  },
});
