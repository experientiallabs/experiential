import type { ReactNode } from "react";
import type { CrewChatKind } from "../../../shared.js";
import { defineSlot } from "./registry.js";
import type { ChatMenuItem, CrewView } from "./types.js";

/** Crew's chat menu items (a bot's or channel's row menu). A feature calls `chatMenuItems.register(...)` from its own file. */
export const chatMenuItems = defineSlot<ChatMenuItem>("chat menu item");

/**
 * An item of the open chat's menu in the window header (beside Find, Compact, Inspector), such as
 * Start a call for a channel. `label` is a function so it follows the language and the open chat.
 */
export interface ChatHeadingItem {
  id: string;
  order?: number;
  appliesTo: readonly CrewChatKind[];
  label(view: CrewView): string;
  icon?: ReactNode;
  /** Shown but not clickable (a call already running elsewhere). */
  disabled?(view: CrewView): boolean;
  run(view: CrewView): void;
}
export const chatHeadingItems = defineSlot<ChatHeadingItem>("chat heading item");
