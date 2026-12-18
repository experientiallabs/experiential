import { useEffect, useRef } from "react";
import { isMac, useCrewShell, type CrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import type { CrewView } from "../slots/types.js";
import { sidebarBots, sidebarChats, stepChat, stepToWanted } from "./order.js";
import { jumpIndex, shortcutFor, type CrewShortcutId } from "./shortcuts.js";
import type { SearchShell } from "../search/hits.js";

/** Focus is in a field that takes typing, where only Cmd/Ctrl shortcuts fire. */
function typingIn(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true;
  return target instanceof HTMLInputElement && !["button", "checkbox", "radio", "range", "submit", "reset", "color", "file"].includes(target.type);
}

function perform(id: CrewShortcutId, event: KeyboardEvent, view: CrewView, shell: CrewShell): boolean {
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
      const target = sidebarBots(view.roster)[(jumpIndex(event, isMac) ?? 0) - 1];
      if (target) view.select({ kind: "bot", id: target.id });
      return true;
    }
    case "previous-chat": go(stepChat(order, view.selected, -1)); return true;
    case "next-chat": go(stepChat(order, view.selected, 1)); return true;
    case "previous-attention": attention(-1); return true;
    case "next-attention": attention(1); return true;
    case "new-bot": shell.newBot(); return true;
    case "new-thread":
      if (bot && !event.repeat) void shell.newThread(bot.id).catch((error: Error) => view.report(error.message));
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
    case "focus-composer": shell.focusComposer(); return true;
    case "inbox": shell.toggleInbox(); return true;
    case "find": {
      // Without an open chat (or before the window offers the bar) the press is left alone.
      const find = (shell as SearchShell).openFind;
      if (!view.selected || !find) return false;
      find();
      return true;
    }
    case "toggle-sidebar": shell.toggleSidebar(); return true;
    // Handled by the composer, the application menu and each dialog.
    case "send": case "new-line": case "settings": case "close": return false;
  }
}

/** Installs the one window keydown listener for every shortcut in `crewShortcuts`. Renders nothing. */
export function CrewShortcuts(): null {
  const view = useCrewView();
  const shell = useCrewShell();
  const latest = useRef({ view, shell });
  latest.current = { view, shell };
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.defaultPrevented || event.isComposing) return;
      // An open dialog (palette, sheet, editor, settings) owns the keyboard; the palette and sheet close themselves on their keys.
      if (document.querySelector("dialog[open]")) return;
      const shortcut = shortcutFor(event, isMac, typingIn(event.target));
      if (!shortcut) return;
      if (perform(shortcut.id, event, latest.current.view, latest.current.shell)) event.preventDefault();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);
  return null;
}
