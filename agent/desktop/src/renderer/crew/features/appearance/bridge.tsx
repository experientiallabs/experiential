import { useEffect } from "react";
import { t } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { load } from "./api.js";
import { requestChat } from "../../chat/commands-bus.js";

/** The sidebar's bot and channel rows in the order shown, hidden bots left out. */
function rows(): HTMLButtonElement[] {
  // Bots and channels only, in sidebar order; feature rows (Library, Automations) are not chats.
  return [...document.querySelectorAll<HTMLButtonElement>("nav[aria-label=\"Crew\"] .crew-row:is([data-crew-row^=\"bot:\"], [data-crew-row^=\"channel:\"]):not([data-hidden])")];
}
function step(direction: 1 | -1): void {
  const list = rows();
  if (!list.length) return;
  const at = list.findIndex((row) => row.getAttribute("aria-current") === "page");
  const next = at === -1 ? (direction === 1 ? 0 : list.length - 1) : (at + direction + list.length) % list.length;
  list[next]!.click();
}
/** Clicks a button by its accessible name, like a person would. */
function press(label: string): void {
  document.querySelector<HTMLButtonElement>(`button[aria-label="${CSS.escape(label)}"]`)?.click();
}

/**
 * Keeps the window in step with the host: reads the settings once, marks the open bot's color for
 * the message bubbles, and runs the app menu's commands.
 */
export function AppearanceBridge({ view }: { view: CrewView }) {
  useEffect(() => { void load(); }, []);
  const color = view.selected?.kind === "bot" ? view.bot?.color : undefined;
  useEffect(() => {
    const root = document.documentElement;
    if (color) root.dataset.crewChatColor = color; else delete root.dataset.crewChatColor;
  }, [color]);
  useCrewFeatureEvent("appearance", "command", (payload) => {
    const { name, index } = payload as { name: string; index?: number };
    switch (name) {
      case "new-bot": press(t("crew.sidebar.newBot")); break;
      case "new-channel": press(t("crew.sidebar.newChannel")); break;
      case "previous-chat": step(-1); break;
      case "next-chat": step(1); break;
      case "open-chat": if (typeof index === "number") rows()[index]?.click(); break;
      case "toggle-sidebar": document.getElementById("conversation-sidebar-toggle")?.click(); break;
      // The chat's own find bar (Cmd/Ctrl+F in the chat does the same).
      case "find": if (view.conversationId) requestChat({ type: "find" }); break;
    }
  });
  // Ctrl+Tab and Ctrl+Shift+Tab move between chats too, as in a browser.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Tab" || !event.ctrlKey || event.altKey || event.metaKey) return;
      event.preventDefault();
      step(event.shiftKey ? -1 : 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return null;
}
