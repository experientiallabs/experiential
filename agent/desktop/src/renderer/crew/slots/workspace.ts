import type { ReactNode } from "react";
import { defineSlot } from "./registry.js";
import type { CrewView } from "./types.js";

/**
 * One place the Workspace page lists (Board, Files, Meeting notes, Automations, ...). Features add
 * their page here instead of a permanent sidebar section; each entry is also a Cmd+K command.
 */
export interface WorkspaceEntry {
  id: string;
  order?: number;
  /** The entry's name; a function so it follows the language. */
  label(): string;
  icon: ReactNode;
  /** A small count that needs the person (cards waiting, automations that need you). A hook. */
  useCount?(view: CrewView): number;
  /** Leaves the entry out (a feature that is off). A hook. */
  useHidden?(view: CrewView): boolean;
  /** Whether this entry's page is the one open. A hook. */
  useOpen?(view: CrewView): boolean;
  open(view: CrewView): void;
}
export const workspaceEntries = defineSlot<WorkspaceEntry>("workspace entry");

/** One item of the sidebar's single "+" menu (New bot, New channel, New department, New automation). */
export interface NewItem { id: string; order?: number; label(): string; run(view: CrewView): void }
export const newItems = defineSlot<NewItem>("new item");

/**
 * Optional groups of the Bots section (departments). `claimed` lists the bots a group shows, so the
 * plain list leaves them out; `render` draws the groups, each bot through the sidebar's own row.
 */
export interface BotGroups {
  id: string;
  order?: number;
  useClaimed(view: CrewView): ReadonlySet<string>;
  /** `note` leads the row's subtitle (a department's "Chief"). */
  render(view: CrewView, row: (botId: string, note?: string) => ReactNode): ReactNode;
}
export const botGroups = defineSlot<BotGroups>("bot groups");
