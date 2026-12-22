import { useEffect, useRef } from "react";
import { isMac, useCrewShell, type CrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import type { CrewView } from "../slots/types.js";
import { requestChat } from "../chat/commands-bus.js";
import { sidebarBots, sidebarChats, stepChat, stepToWanted } from "./order.js";
import { crewShortcuts, jumpIndex, shortcutFor, type CrewShortcutId, type ShortcutRun } from "./shortcuts.js";

/** Focus is in a field that takes typing, where only Cmd/Ctrl shortcuts fire. */
function typingIn(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true;
  return target instanceof HTMLInputElement && !["button", "checkbox", "radio", "range", "submit", "reset", "color", "file"].includes(target.type);
}

/** Runs a built-in shortcut. False leaves the press to the page (no open chat for find, for example). */
function perform(id: CrewShortcutId, { event, index, view, shell }: ShortcutRun): boolean {
  const order = sidebarChats(view.roster);
  const bot = view.bot && !view.bot.archivedAt ? view.bot : undefined;
  const go = (chat: ReturnType<typeof stepChat>) => { if (chat) view.select(chat); };
  const attention = (step: 1 | -1) => go(stepToWanted(order, view.selected, step, (chat) => {
    const activity = view.activity(chat);
    return activity.unread || activity.awaitingApproval;
  }));
  switch (id) {
    case "palette": shell.openPalette(); return true;
    case "shortcuts": shell.openShortcuts(); return true;
    case "jump": {
      const number = index ?? (event ? jumpIndex(event, isMac) : null) ?? 0;
      const target = sidebarBots(view.roster)[number - 1];
      if (target) view.select({ kind: "bot", id: target.id });
      return true;
    }
    case "previous-chat": go(stepChat(order, view.selected, -1)); return true;
    case "next-chat": go(stepChat(order, view.selected, 1)); return true;
    case "previous-attention": attention(-1); return true;
    case "next-attention": attention(1); return true;
    case "new-bot": shell.newBot(); return true;
    case "new-thread":
      if (bot && !event?.repeat) void shell.newThread(bot.id).catch((error: Error) => view.report(error.message));
      return true;
    case "bot-settings": if (bot) shell.openSettings(bot.id); return true;
    case "pause-bot":
      if (bot) {
        const paused = !bot.paused;
        void window.desktop.crew.setFlags({ kind: "bot", id: bot.id }, { paused }).then(() => {
          shell.toast(paused ? `${bot.name} is paused` : `${bot.name} resumed`);
          return view.refresh();
        }, (error: Error) => view.report(error.message));
      }
      return true;
    case "stop": {
      const conversation = view.selected ? shell.conversationOf(view.selected) : null;
      if (conversation) void window.desktop.stop(conversation).catch((error: Error) => view.report(error.message));
      return true;
    }
    case "start-fresh":
      if (!view.conversationId) return false;
      requestChat({ type: "start-fresh", conversationId: view.conversationId });
      return true;
    case "focus-composer": shell.focusComposer(); return true;
    case "inbox": shell.toggleInbox(); return true;
    // The open chat's own find bar; without an open chat the press is left alone.
    case "find":
      if (!view.conversationId) return false;
      requestChat({ type: "find" });
      return true;
    case "toggle-sidebar": shell.toggleSidebar(); return true;
    // Handled by the composer, the application menu and each dialog.
    default: return false;
  }
}

/** The window as the mounted listener last saw it, for commands from the app menu. */
let latest: { view: CrewView; shell: CrewShell } | null = null;

/** Runs a registry shortcut by id, as a press would (the app menu's commands come here). False when nothing ran. */
export function runCrewShortcut(id: CrewShortcutId, index?: number): boolean {
  // Like a key press: an open dialog owns the window, so an app menu item (Find) never opens behind it (D-002).
  if (!latest || document.querySelector("dialog[open]")) return false;
  const run: ShortcutRun = { event: null, ...(index !== undefined ? { index } : {}), ...latest };
  const entry = crewShortcuts.find((item) => item.id === id);
  return entry?.run ? entry.run(run) : perform(id, run);
}

/** Installs the one window keydown listener for every shortcut in the registry. Renders nothing. */
export function CrewShortcuts(): null {
  const view = useCrewView();
  const shell = useCrewShell();
  const current = useRef({ view, shell });
  current.current = { view, shell };
  latest = current.current;
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.defaultPrevented || event.isComposing) return;
      // An open dialog (palette, sheet, editor, settings) owns the keyboard; the palette and sheet close themselves on their keys.
      if (document.querySelector("dialog[open]")) return;
      const entry = shortcutFor(event, isMac, typingIn(event.target));
      if (!entry) return;
      const run: ShortcutRun = { event, ...current.current };
      if (entry.run ? entry.run(run) : perform(entry.id, run)) event.preventDefault();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => { window.removeEventListener("keydown", onKeyDown); latest = null; };
  }, []);
  return null;
}
