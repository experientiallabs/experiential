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
  /** One short line under the name: what the page holds. */
  description(): string;
  icon: ReactNode;
  /** A live line instead of the description when there is something to say ("3 open cards"). A hook. */
  useDetail?(view: CrewView): string | null;
  /** A small count that needs the person (cards waiting, automations that need you). A hook. */
  useCount?(view: CrewView): number;
  /** Leaves the entry out (a feature that is off). A hook. */
  useHidden?(view: CrewView): boolean;
  /** Whether this entry's page is the one open. A hook. */
  useOpen?(view: CrewView): boolean;
  open(view: CrewView): void;
}
export const workspaceEntries = defineSlot<WorkspaceEntry>("workspace entry");

/** One item of the sidebar's single "+" menu (New department, New automation, Import…). `order` 80 and up is a way to bring things in (Import…), listed with Templates after the creates. */
/** `hidden` leaves the item out of the menu for now (a surface the account does not have). */
export interface NewItem { id: string; order?: number; label(): string; run(view: CrewView): void; hidden?(): boolean }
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
  /**
   * A bot row dragged onto another bot's row. `onto` says whether a drop on the middle of the target
   * means "group these two" (null: only before/after). `land` returns true when the group handled the
   * drop, so the sidebar does not also reorder.
   */
  botDrop?: {
    onto(sourceId: string, targetId: string): boolean;
    land(sourceId: string, targetId: string, place: "onto" | "before" | "after", view: CrewView): boolean;
  };
}
export const botGroups = defineSlot<BotGroups>("bot groups");
