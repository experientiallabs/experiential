import type { CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewThreadFolder } from "../../../shared.js";
import type { MenuAction } from "../ChatMenu.js";
import { isMac, type CrewChatStatus, type CrewShell } from "../shell.js";
import { shortcutKeys } from "../palette/shortcuts.js";
import { chatMenuItems } from "../slots/chat-menu.js";
import { t } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { foldersOf, isSnoozed, metaOf, snoozeChoices, snoozeFor, snoozeLabel } from "./folders.js";
import type { ThreadEntry } from "./model.js";

/** Folder actions the sidebar owns: its folder dialog. */
export interface FolderDeps {
  /** Opens Folder settings for a folder, or a new folder (that `file` goes into once saved). */
  editFolder(bot: CrewBot, folder: CrewThreadFolder | null, file?: CrewChat): void;
}
interface Deps { view: CrewView; shell: CrewShell; folders?: FolderDeps }

const crew = () => window.desktop.crew;

/** A shortcut's first way to press it, as one hint ("⌘⇧N", "Ctrl+Shift+N"). */
const keysOf = (id: Parameters<typeof shortcutKeys>[0]) => (shortcutKeys(id, isMac)[0] ?? []).join(isMac ? "" : "+") || undefined;

/** The features' items for a record, after a separator. */
function featureItems(kind: CrewChatKind, record: CrewBot | CrewChannel, view: CrewView): MenuAction[] {
  return chatMenuItems.entries().filter((item) => (item.appliesTo ?? ["bot"]).includes(kind) && !item.hidden?.(record, view))
    .map((item, index): MenuAction => ({ id: `feature-${item.id}`, label: item.label, separated: index === 0, run: () => {
      void Promise.resolve().then(() => item.run(record, view)).catch((error: Error) => view.report(error.message));
    } }));
}

function readItem(chat: CrewChat, unread: boolean, { shell }: Deps): MenuAction {
  return unread
    ? { id: "read", label: t("shellui.menu.markRead"), run: () => void shell.run(() => crew().markRead(chat)) }
    : { id: "unread", label: t("shellui.menu.markUnread"), run: () => void shell.run(() => crew().setFlags(chat, { unread: true })) };
}

export function botMenu(bot: CrewBot, status: CrewChatStatus, deps: Deps): MenuAction[] {
  const { view, shell } = deps;
  const chat: CrewChat = { kind: "bot", id: bot.id };
  const active = view.roster.bots.filter((entry) => entry.archivedAt === null);
  const allPaused = active.length > 0 && active.every((entry) => entry.paused);
  return [
    { id: "pin", label: bot.pinned ? t("crew.sidebar.unpin") : t("crew.sidebar.pin"), run: () => void shell.run(() => crew().setFlags(chat, { pinned: !bot.pinned })) },
    readItem(chat, bot.unread, deps),
    { id: "chief", label: shell.crewSettings?.chiefId === bot.id ? t("shellui.menu.removeChief") : t("shellui.menu.makeChief"),
      run: () => void shell.run(async () => { await crew().setChief(shell.crewSettings?.chiefId === bot.id ? null : bot.id); await shell.refreshSettings(); }) },
    { id: "new-thread", label: t("shellui.threads.new"), separated: true, shortcut: keysOf("new-thread"), run: () => void shell.newThread(bot.id) },
    { id: "threads", label: t("shellui.menu.viewThreads"), run: () => { view.select(chat); shell.openPanel("threads"); } },
    ...(deps.folders ? [{ id: "new-folder", label: t("shellui.folders.new"), run: () => deps.folders!.editFolder(bot, null) }] : []),
    { id: "profile", label: t("shellui.menu.editProfile"), separated: true, shortcut: keysOf("bot-settings"), run: () => shell.openSettings(bot.id) },
    { id: "more", label: t("shellui.profile.more"), run: () => {}, submenu: [
      { id: "rename", label: t("shellui.threads.rename"), shortcut: "F2", run: () => shell.setRenaming(bot.id) },
      { id: "duplicate", label: t("crew.sidebar.duplicate"), run: () => void shell.run(async () => { const copy = await crew().duplicateBot(bot.id); view.select({ kind: "bot", id: copy.id }); }) },
      { id: "copy-id", label: t("shellui.menu.copyId"), run: () => void shell.run(() => window.desktop.copyText(bot.conversationId)) },
    ] },
    // The one pause state (the shell's tray, settings and chat controls change the same flags).
    { id: "pause", label: bot.paused ? t("pause.menuResume") : t("pause.menuPause"), separated: true, shortcut: keysOf("pause-bot"), run: () => void shell.run(() => crew().setFlags(chat, { paused: !bot.paused })) },
    { id: "pause-all", label: allPaused ? t("tray.resumeAll") : t("pause.menuPauseAll"), run: () => void shell.run(() => crew().pauseAll(!allPaused)) },
    ...(status.working ? [{ id: "stop", label: t("shellui.menu.stopWork"), run: () => void shell.run(() => crew().stopBot(bot.id)) }] : []),
    { id: "hide", label: bot.hidden ? t("crew.sidebar.show") : t("crew.sidebar.hide"), run: () => void shell.run(() => crew().setFlags(chat, { hidden: !bot.hidden })) },
    { id: "archive", label: t("shellui.settings.row.archive"), run: () => void shell.run(async () => {
      await crew().archiveBot(bot.id, true);
      shell.toast(t("shellui.menu.archivedBot", { name: bot.name }), () => shell.run(() => crew().archiveBot(bot.id, false)));
    }) },
    ...featureItems("bot", bot, view),
    { id: "remove", label: t("shellui.menu.deleteBot"), danger: true, separated: true, run: () => shell.removeBot(bot) },
  ];
}

export function channelMenu(channel: CrewChannel, deps: Deps): MenuAction[] {
  const { view, shell } = deps;
  const chat: CrewChat = { kind: "channel", id: channel.id };
  return [
    { id: "pin", label: channel.pinned ? t("crew.sidebar.unpin") : t("crew.sidebar.pin"), run: () => void shell.run(() => crew().setFlags(chat, { pinned: !channel.pinned })) },
    readItem(chat, channel.unread, deps),
    { id: "rename", label: t("shellui.threads.rename"), separated: true, run: () => shell.setRenaming(channel.id) },
    { id: "edit", label: t("common.edit"), run: () => shell.edit(chat) },
    ...featureItems("channel", channel, view),
    { id: "remove", label: t("common.remove"), danger: true, separated: true, run: () => shell.removeChannel(channel) },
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
    { id: "folder", label: t("shellui.menu.moveToFolder"), separated: true, run: () => {}, submenu: moveToFolderItems(bot, chat, meta.folder, { shell, folders }) },
    snoozed
      ? { id: "unsnooze", label: t("shellui.threads.unsnooze"), run: () => void shell.run(() => crew().setThreadMeta(chat, { snooze: null })) }
      : { id: "snooze", label: t("shellui.menu.snooze"), run: () => {}, submenu: snoozeItems(chat, shell, leave) },
  ];
  return [
    ...(entry.main ? [] : [
      { id: "rename", label: t("shellui.threads.rename"), run: () => shell.setRenaming(entry.id) },
      { id: "main", label: t("shellui.threads.setMain"), run: () => void shell.run(() => crew().setMainThread(chat)) },
      { id: "archive", label: t("shellui.settings.row.archive"), run: () => void shell.run(async () => { await crew().archiveThread(chat, true); leave(); }) },
    ]),
    ...filing,
    { id: "copy-id", label: t("shellui.menu.copyId"), separated: !entry.main, run: () => void shell.run(() => window.desktop.copyText(entry.id)) },
    ...(entry.main ? [] : [{ id: "delete", label: t("shellui.settings.row.delete"), danger: true, separated: true, run: () => void shell.run(async () => { if (await crew().deleteThread(chat)) leave(); }) }]),
  ];
}

/** "No folder", each folder (the current one checked), and New folder. */
export function moveToFolderItems(bot: CrewBot, chat: CrewChat, current: string | undefined, { shell, folders }: { shell: CrewShell; folders: FolderDeps }): MenuAction[] {
  const file = (folder: string | null) => () => void shell.run(() => crew().setThreadMeta(chat, { folder }));
  return [
    { id: "none", label: t("shellui.menu.noFolder"), checked: !current, run: file(null) },
    ...foldersOf(bot).map((folder) => ({ id: `f-${folder.id}`, label: folder.name, checked: folder.id === current, run: file(folder.id) })),
    { id: "new", label: t("shellui.folders.new"), separated: true, checked: false, run: () => folders.editFolder(bot, null, chat) },
  ];
}

export function snoozeItems(chat: CrewChat, shell: CrewShell, leave: () => void): MenuAction[] {
  return snoozeChoices.map((choice) => ({ id: choice, label: snoozeLabel(choice), run: () => void shell.run(async () => {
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
