import type { CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewThreadFolder } from "../../../shared.js";
import type { MenuAction } from "../ChatMenu.js";
import type { CrewChatStatus, CrewShell } from "../shell.js";
import { chatMenuItems } from "../slots/chat-menu.js";
import { t } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { foldersOf, isSnoozed, metaOf, snoozeFor, snoozeLabels, type SnoozeChoice } from "./folders.js";
import type { ThreadEntry } from "./model.js";

/** Folder actions the sidebar owns: its folder dialog and a second menu at the same place. */
export interface FolderDeps {
  /** Opens Folder settings for a folder, or a new folder (that `file` goes into once saved). */
  editFolder(bot: CrewBot, folder: CrewThreadFolder | null, file?: CrewChat): void;
  submenu(label: string, actions: MenuAction[]): void;
}
interface Deps { view: CrewView; shell: CrewShell; folders?: FolderDeps }

const crew = () => window.desktop.crew;

/** The features' items for a record, after a separator. */
function featureItems(kind: CrewChatKind, record: CrewBot | CrewChannel, view: CrewView): MenuAction[] {
  return chatMenuItems.entries().filter((item) => (item.appliesTo ?? ["bot"]).includes(kind) && !item.hidden?.(record, view))
    .map((item, index): MenuAction => ({ id: `feature-${item.id}`, label: item.label, separated: index === 0, run: () => {
      void Promise.resolve().then(() => item.run(record, view)).catch((error: Error) => view.report(error.message));
    } }));
}

function readItem(chat: CrewChat, unread: boolean, { shell }: Deps): MenuAction {
  return unread
    ? { id: "read", label: "Mark as read", run: () => void shell.run(() => crew().markRead(chat)) }
    : { id: "unread", label: "Mark as unread", run: () => void shell.run(() => crew().setFlags(chat, { unread: true })) };
}

export function botMenu(bot: CrewBot, status: CrewChatStatus, deps: Deps): MenuAction[] {
  const { view, shell } = deps;
  const chat: CrewChat = { kind: "bot", id: bot.id };
  const active = view.roster.bots.filter((entry) => entry.archivedAt === null);
  const allPaused = active.length > 0 && active.every((entry) => entry.paused);
  return [
    { id: "pin", label: bot.pinned ? "Unpin" : "Pin", run: () => void shell.run(() => crew().setFlags(chat, { pinned: !bot.pinned })) },
    readItem(chat, bot.unread, deps),
    { id: "chief", label: shell.crewSettings?.chiefId === bot.id ? "Remove Chief of Staff" : "Make Chief of Staff",
      run: () => void shell.run(async () => { await crew().setChief(shell.crewSettings?.chiefId === bot.id ? null : bot.id); await shell.refreshSettings(); }) },
    { id: "new-thread", label: "New thread", separated: true, run: () => void shell.newThread(bot.id) },
    { id: "threads", label: "View threads", run: () => { view.select(chat); shell.openPanel("threads"); } },
    ...(deps.folders ? [{ id: "new-folder", label: "New folder", run: () => deps.folders!.editFolder(bot, null) }] : []),
    { id: "rename", label: "Rename", separated: true, run: () => shell.setRenaming(bot.id) },
    { id: "profile", label: "Edit profile", run: () => shell.openSettings(bot.id) },
    { id: "duplicate", label: "Duplicate", run: () => void shell.run(async () => { const copy = await crew().duplicateBot(bot.id); view.select({ kind: "bot", id: copy.id }); }) },
    { id: "copy-id", label: "Copy conversation ID", run: () => void shell.run(() => window.desktop.copyText(bot.conversationId)) },
    // The one pause state (the shell's tray, settings and chat controls change the same flags).
    { id: "pause", label: bot.paused ? t("pause.menuResume") : t("pause.menuPause"), separated: true, run: () => void shell.run(() => crew().setFlags(chat, { paused: !bot.paused })) },
    { id: "pause-all", label: allPaused ? t("tray.resumeAll") : t("pause.menuPauseAll"), run: () => void shell.run(() => crew().pauseAll(!allPaused)) },
    ...(status.working ? [{ id: "stop", label: "Stop work", run: () => void shell.run(() => crew().stopBot(bot.id)) }] : []),
    { id: "hide", label: bot.hidden ? "Show in sidebar" : "Hide from sidebar", run: () => void shell.run(() => crew().setFlags(chat, { hidden: !bot.hidden })) },
    { id: "archive", label: "Archive", run: () => void shell.run(async () => {
      await crew().archiveBot(bot.id, true);
      shell.toast(`Archived ${bot.name}`, () => shell.run(() => crew().archiveBot(bot.id, false)));
    }) },
    ...featureItems("bot", bot, view),
    { id: "remove", label: "Delete bot", danger: true, separated: true, run: () => shell.removeBot(bot) },
  ];
}

export function channelMenu(channel: CrewChannel, deps: Deps): MenuAction[] {
  const { view, shell } = deps;
  const chat: CrewChat = { kind: "channel", id: channel.id };
  return [
    { id: "pin", label: channel.pinned ? "Unpin" : "Pin", run: () => void shell.run(() => crew().setFlags(chat, { pinned: !channel.pinned })) },
    readItem(chat, channel.unread, deps),
    { id: "rename", label: "Rename", separated: true, run: () => shell.setRenaming(channel.id) },
    { id: "edit", label: "Edit", run: () => shell.edit(chat) },
    ...featureItems("channel", channel, view),
    { id: "remove", label: "Remove", danger: true, separated: true, run: () => shell.removeChannel(channel) },
  ];
}

/** A thread's chat: a bot's main conversation is the bot itself. */
export const threadChat = (bot: CrewBot, entry: ThreadEntry): CrewChat => entry.main ? { kind: "bot", id: bot.id } : { kind: "bot", id: bot.id, thread: entry.id };

export function threadMenu(bot: CrewBot, entry: ThreadEntry, { view, shell, folders }: Deps): MenuAction[] {
  const chat: CrewChat = { kind: "bot", id: bot.id, thread: entry.id };
  const leave = () => { if (view.selected?.kind === "bot" && view.selected.thread === entry.id) view.select({ kind: "bot", id: bot.id }); };
  const meta = metaOf(bot, entry.id);
  const snoozed = isSnoozed(meta.snooze, entry.updatedAt, Date.now());
  const filing: MenuAction[] = entry.main || !folders ? [] : [
    { id: "folder", label: "Move to folder", separated: true, run: () => folders.submenu("Move to folder", moveToFolderItems(bot, chat, meta.folder, { shell, folders })) },
    snoozed
      ? { id: "unsnooze", label: "Stop snoozing", run: () => void shell.run(() => crew().setThreadMeta(chat, { snooze: null })) }
      : { id: "snooze", label: "Snooze", run: () => folders.submenu("Snooze", snoozeItems(chat, shell, leave)) },
  ];
  return [
    ...(entry.main ? [] : [
      { id: "rename", label: "Rename", run: () => shell.setRenaming(entry.id) },
      { id: "main", label: "Set as main thread", run: () => void shell.run(() => crew().setMainThread(chat)) },
      { id: "archive", label: "Archive", run: () => void shell.run(async () => { await crew().archiveThread(chat, true); leave(); }) },
    ]),
    ...filing,
    { id: "copy-id", label: "Copy conversation ID", separated: !entry.main, run: () => void shell.run(() => window.desktop.copyText(entry.id)) },
    ...(entry.main ? [] : [{ id: "delete", label: "Delete", danger: true, separated: true, run: () => void shell.run(async () => { if (await crew().deleteThread(chat)) leave(); }) }]),
  ];
}

/** "No folder", each folder (the current one marked), and New folder. */
export function moveToFolderItems(bot: CrewBot, chat: CrewChat, current: string | undefined, { shell, folders }: { shell: CrewShell; folders: FolderDeps }): MenuAction[] {
  const file = (folder: string | null) => () => void shell.run(() => crew().setThreadMeta(chat, { folder }));
  return [
    { id: "none", label: current ? "No folder" : "No folder (current)", run: file(null) },
    ...foldersOf(bot).map((folder) => ({ id: `f-${folder.id}`, label: `${folder.icon} ${folder.name}${folder.id === current ? " (current)" : ""}`, run: file(folder.id) })),
    { id: "new", label: "New folder", separated: true, run: () => folders.editFolder(bot, null, chat) },
  ];
}

export function snoozeItems(chat: CrewChat, shell: CrewShell, leave: () => void): MenuAction[] {
  return (Object.keys(snoozeLabels) as SnoozeChoice[]).map((choice) => ({ id: choice, label: snoozeLabels[choice], run: () => void shell.run(async () => {
    await crew().setThreadMeta(chat, { snooze: snoozeFor(choice, Date.now()) });
    leave();
  }) }));
}

/** Saves a new name typed in a row. Empty or unchanged names change nothing. */
export async function rename(target: { kind: "bot"; bot: CrewBot } | { kind: "channel"; channel: CrewChannel } | { kind: "thread"; chat: CrewChat }, name: string): Promise<void> {
  switch (target.kind) {
    case "bot": await crew().patchBot(target.bot.id, { name }); return;
    case "channel": {
      const { channel } = target;
      await crew().saveChannel(channel.id, { name, leadId: channel.leadId, memberIds: channel.memberIds, instructions: channel.instructions, folder: channel.folder, responder: channel.responder });
      return;
    }
    case "thread": await crew().renameThread(target.chat, name); return;
  }
}
