import { useEffect } from "react";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { runCrewShortcut } from "../../palette/CrewShortcuts.js";
import { accept, load } from "./api.js";
import type { AppearanceStatus } from "../../../../main/crew-features/appearance/index.js";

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
  // A change made outside the window (a bot's app_settings) applies here at once.
  useCrewFeatureEvent("appearance", "changed", (payload) => { accept(payload as AppearanceStatus); });
  useCrewFeatureEvent("appearance", "command", (payload) => {
    const { name, index } = payload as { name: string; index?: number };
    runCrewShortcut(name, index);
  });
  return null;
}
