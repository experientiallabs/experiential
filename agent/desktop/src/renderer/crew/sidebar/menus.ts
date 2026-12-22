import type { CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewThreadFolder } from "../../../shared.js";
import type { MenuAction } from "../ChatMenu.js";
import { isMac, type CrewChatStatus, type CrewShell } from "../shell.js";
import { shortcutKeys } from "../palette/shortcuts.js";
import { readAdvanced } from "../../components/SettingsDialog.js";
import { chatMenuItems } from "../slots/chat-menu.js";
import { t } from "../locales/use-locale.js";
import { archiveItemState } from "../archive-item.js";
import { rowsApi } from "../features/rows/store.js";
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

/** Rename's key: F2 is a Windows and Linux idiom; on macOS the menu shows none. */
const RENAME_KEY = isMac ? undefined : "F2";

/**
 * The features' items for a record, in the menu's More submenu: `share` picks the ones that share or save
 * the chat (Share and save), otherwise the rest.
 */
function featureItems(kind: CrewChatKind, record: CrewBot | CrewChannel, view: CrewView, share: boolean): MenuAction[] {
  return chatMenuItems.entries().filter((item) => (item.appliesTo ?? ["bot"]).includes(kind) && (item.group === "share") === share && !item.hidden?.(record, view))
    .map((item, index): MenuAction => ({ id: `feature-${item.id}`, label: item.label, separated: index === 0, run: () => {
      void Promise.resolve().then(() => item.run(record, view)).catch((error: Error) => view.report(error.message));
    } }));
}

function readItem(chat: CrewChat, unread: boolean, { shell }: Deps): MenuAction {
  return unread
    ? { id: "read", label: t("shellui.menu.markRead"), run: () => void shell.run(() => crew().markRead(chat)) }
    : { id: "unread", label: t("shellui.menu.markUnread"), run: () => void shell.run(() => crew().setFlags(chat, { unread: true })) };
}

/**
 * A bot's row menu: eight items in three groups (conversations; pin, unread, pause; Settings, More,
 * Delete). More keeps eight: Rename, Duplicate, Chief of Staff, Hide, Archive, the features' own items
 * (Move to department, routine updates), and Share and save (copy link, export, template, skill, and the
 * conversation ID in Advanced mode). State adds a line only while it applies (Stop work while working, a
 * department's chief). The whole crew's pause is the tray's and the palette's, never a bot's menu.
 */
export function botMenu(bot: CrewBot, status: CrewChatStatus, deps: Deps): MenuAction[] {
  const { view, shell } = deps;
  const chat: CrewChat = { kind: "bot", id: bot.id };
  const chief = shell.crewSettings?.chiefId === bot.id;
  return [
    { id: "new-thread", label: t("shellui.threads.new"), shortcut: keysOf("new-thread"), run: () => void shell.newThread(bot.id) },
    { id: "threads", label: t("shellui.menu.viewThreads"), run: () => { view.select(chat); shell.openPanel("threads"); } },
    ...threadItems(bot, deps),
    { id: "pin", label: bot.pinned ? t("crew.sidebar.unpin") : t("crew.sidebar.pin"), separated: true, run: () => void shell.run(() => crew().setFlags(chat, { pinned: !bot.pinned })) },
    readItem(chat, bot.unread, deps),
    // The one pause state (the shell's tray, settings and chat controls change the same flags).
    { id: "pause", label: bot.paused ? t("pause.menuResume") : t("pause.menuPause"), shortcut: keysOf("pause-bot"), run: () => void shell.run(() => crew().setFlags(chat, { paused: !bot.paused })) },
    { id: "settings", label: t("shellui.menu.settings"), separated: true, shortcut: keysOf("bot-settings"), run: () => shell.openSettings(bot.id) },
    { id: "more", label: t("shellui.profile.more"), run: () => {}, submenu: [
      { id: "rename", label: t("shellui.menu.rename"), shortcut: RENAME_KEY, run: () => shell.setRenaming(bot.id) },
      { id: "duplicate", label: t("crew.sidebar.duplicate"), run: () => void shell.run(async () => { const copy = await crew().duplicateBot(bot.id); view.select({ kind: "bot", id: copy.id }); }) },
      { id: "chief", label: chief ? t("shellui.menu.removeChief") : t("shellui.menu.makeChief"),
        run: () => void shell.run(async () => { await crew().setChief(chief ? null : bot.id); await shell.refreshSettings(); }) },
      ...(status.working ? [{ id: "stop", label: t("shellui.menu.stopWork"), run: () => void shell.run(() => crew().stopBot(bot.id)) }] : []),
      { id: "hide", label: bot.hidden ? t("crew.sidebar.show") : t("crew.sidebar.hide"), separated: true, run: () => void shell.run(() => crew().setFlags(chat, { hidden: !bot.hidden })) },
      { id: "archive", label: t("shellui.settings.row.archive"), ...archiveItemState(view.roster, bot.id), run: () => void shell.run(async () => {
        await crew().archiveBot(bot.id, true);
        shell.toast(t("shellui.menu.archivedBot", { name: bot.name }), () => shell.run(() => crew().archiveBot(bot.id, false)));
      }) },
      ...featureItems("bot", bot, view, false),
      // The conversation ID is Advanced mode's, beside the other copy and export items.
      ...shareItems([...featureItems("bot", bot, view, true),
        ...(readAdvanced() ? [{ id: "copy-id", label: t("shellui.menu.copyId"), run: () => void shell.run(() => window.desktop.copyText(bot.conversationId)) }] : [])]),
    ] },
    { id: "remove", label: t("shellui.menu.delete"), danger: true, run: () => shell.removeBot(bot) },
  ];
}

/** A bot's conversation actions: mark them all read, a new folder, and deleting its archived threads (with how many). */
function threadItems(bot: CrewBot, { view, shell, folders }: Deps): MenuAction[] {
  const archived = bot.threads.filter((id) => view.state.conversations.find((entry) => entry.id === id)?.archived);
  return [
    { id: "read-all", label: t("roster.bot.markAllRead"), run: () => void shell.run(() => markBotRead(bot)) },
    ...(folders ? [{ id: "new-folder", label: `${t("shellui.folders.new")}…`, run: () => folders.editFolder(bot, null) }] : []),
    ...(archived.length ? [{ id: "delete-archived", label: t("roster.bot.deleteArchived", { count: archived.length }), run: () => void shell.run(async () => {
      await crew().deleteThreads(archived.map((thread) => ({ kind: "bot" as const, id: bot.id, thread })));
    }) }] : []),
  ];
}

/** The share group as one submenu ("Share and save"), or nothing when no feature adds one. */
function shareItems(items: MenuAction[]): MenuAction[] {
  return items.length ? [{ id: "share", label: t("shellui.menu.shareAndSave"), separated: true, run: () => {}, submenu: items.map((item) => ({ ...item, separated: false })) }] : [];
}

/** A channel's row menu, in the bot menu's words: pin and unread; Rename, Settings, More (features), Delete. */
export function channelMenu(channel: CrewChannel, deps: Deps): MenuAction[] {
  const { view, shell } = deps;
  const chat: CrewChat = { kind: "channel", id: channel.id };
  const features = [...featureItems("channel", channel, view, false), ...featureItems("channel", channel, view, true)]
    .map((item, index) => ({ ...item, separated: index === 0 ? false : item.separated }));
  return [
    { id: "pin", label: channel.pinned ? t("crew.sidebar.unpin") : t("crew.sidebar.pin"), run: () => void shell.run(() => crew().setFlags(chat, { pinned: !channel.pinned })) },
    readItem(chat, channel.unread, deps),
    { id: "rename", label: t("shellui.menu.rename"), separated: true, shortcut: RENAME_KEY, run: () => shell.setRenaming(channel.id) },
    { id: "settings", label: t("shellui.menu.settings"), run: () => shell.openChannelSettings(channel.id) },
    // A channel's description is a Room setting; its conversation ID is what Help and the CLI ask for.
    { id: "description", label: t("teams.channel.editDescription"), run: () => shell.openChannelSettings(channel.id, "rooms") },
    { id: "copy-id", label: t("shellui.menu.copyId"), run: () => void shell.run(() => window.desktop.copyText(channel.conversationId)) },
    ...(features.length ? [{ id: "more", label: t("shellui.profile.more"), run: () => {}, submenu: features }] : []),
    { id: "remove", label: t("shellui.menu.delete"), danger: true, run: () => shell.removeChannel(channel) },
  ];
}

/** The deep link that opens a bot's conversation: its main one opens the bot. */
export function threadLink(bot: CrewBot, entry: ThreadEntry): string {
  return entry.main ? `exp-crew://bot/${bot.id}` : `exp-crew://thread/${entry.id}?owner=${bot.id}`;
}

/** Every conversation of a bot is read: its own unread mark and each thread's. */
export async function markBotRead(bot: CrewBot): Promise<void> {
  await rowsApi.read([bot.conversationId, ...bot.threads]);
  if (bot.unread) await crew().markRead({ kind: "bot", id: bot.id });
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
      { id: "regenerate", label: t("roster.thread.regenerate"), run: () => void shell.run(() => crew().nameThreads([chat])) },
      { id: "main", label: t("shellui.threads.setMain"), run: () => void shell.run(() => crew().setMainThread(chat)) },
      { id: "pin", label: meta.pinned ? t("chatActions.unpin") : t("chatActions.pin"), run: () => void shell.run(() => crew().setThreadMeta(chat, { pinned: !meta.pinned })) },
      { id: "done", label: meta.done ? t("chatActions.notDone") : t("chatActions.markDone"), run: () => void shell.run(async () => { await crew().setThreadMeta(chat, { done: !meta.done }); if (!meta.done) leave(); }) },
      { id: "archive", label: t("shellui.settings.row.archive"), run: () => void shell.run(async () => { await crew().archiveThread(chat, true); leave(); }) },
    ]),
    ...filing,
    // A link that opens this conversation from anywhere (the open-link path, exp-crew://).
    { id: "copy-link", label: t("sharing.copyLink"), separated: !entry.main, run: () => void shell.run(() => window.desktop.copyText(threadLink(bot, entry))) },
    { id: "copy-id", label: t("shellui.menu.copyId"), run: () => void shell.run(() => window.desktop.copyText(entry.id)) },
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
