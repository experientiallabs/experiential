import { useEffect } from "react";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { runCrewShortcut } from "../../palette/CrewShortcuts.js";
import { load } from "./api.js";

/**
 * Keeps the window in step with the host: reads the settings once, marks the open bot's color for
 * the message bubbles, and runs the app menu's commands. A command is the id of a shortcut in the
 * window's one registry (palette/shortcuts.ts), so the menu and the key do the same thing.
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
    runCrewShortcut(name, index);
  });
  return null;
}
