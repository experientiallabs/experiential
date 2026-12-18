import { useEffect, useRef } from "react";
import type { CrewChat } from "../../../../shared.js";
import { openSettings, settingsSections as builtInSections } from "../../../components/SettingsDialog.js";
import { setLocale } from "../../locales/use-locale.js";
import { settingsSections } from "../../slots/settings.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { SHELL, shell, useShellStatus } from "./api.js";

const sectionId = (section: string | null): string => {
  if (!section) return "general";
  if ((builtInSections as readonly string[]).includes(section)) return section;
  return settingsSections.entries().some((entry) => entry.id === section) ? `crew-${section}` : "general";
};

/**
 * The renderer side of the shell, drawn as an empty overlay: it tells the host which chat is open,
 * opens chats for notifications and links, and keeps the window's language.
 */
export function ShellBridge({ view }: { view: CrewView }) {
  const { status } = useShellStatus();
  const ready = useRef(false);
  const { select, report } = view;
  useEffect(() => { if (status) setLocale(status.locale); }, [status?.locale]);
  // The open chat: its notices are read, and its replies don't raise banners.
  const selectedKey = view.selected ? `${view.selected.kind}:${view.selected.id}` : "";
  useEffect(() => { void shell.focus(view.selected).catch(() => {}); }, [selectedKey]);
  // Unread chats changed: the dock badge and tray follow.
  const unread = view.roster.bots.filter((bot) => bot.unread).length + view.roster.channels.filter((channel) => channel.unread).length;
  useEffect(() => { void shell.focus(view.selected).catch(() => {}); }, [unread]);
  // Links that arrived while the window loaded open once the roster is here.
  const loaded = view.roster.bots.length > 0 || view.state.connected;
  useEffect(() => {
    if (!loaded || ready.current) return;
    ready.current = true;
    void shell.ready().catch(() => {});
  }, [loaded]);
  useCrewFeatureEvent(SHELL, "open", (payload) => {
    const chat = payload as CrewChat;
    if (chat && (chat.kind === "bot" || chat.kind === "channel")) {
      // A settings sheet would hide the chat the person asked for.
      document.querySelector<HTMLDialogElement>("dialog.settings-sheet[open]")?.close();
      select(chat);
    }
  });
  useCrewFeatureEvent(SHELL, "settings", (payload) => openSettings(sectionId(typeof payload === "string" ? payload : null)));
  useCrewFeatureEvent(SHELL, "notice", (payload) => { if (typeof payload === "string") report(payload); });
  return null;
}
