import { defineSlot } from "./registry.js";
import type { ReactNode } from "react";
import type { CrewChat } from "../../../shared.js";
import type { SidebarSection } from "./types.js";

/** Crew's sidebar sections. A feature calls `sidebarSections.register(...)` from its own file. */
export const sidebarSections = defineSlot<SidebarSection>("sidebar section");

/**
 * A word about a bot or channel row from a feature ("'Morning brief' didn't finish"), shown in the
 * row's muted line while the row has no work, approval, pause or queue to say. `useNote` is a hook,
 * called on every row; `lastAt` is when the row's newest line came in, so a note can step aside for what came after.
 */
export interface RowNote { id: string; order?: number; useNote(chat: CrewChat, lastAt: number | null): string | null }
export const rowNotes = defineSlot<RowNote>("sidebar row note");

/**
 * A short status beside a thread row from a feature (the board's card status on a card's thread),
 * on the sidebar's thread rows and the channel's thread list. `useChip` is a hook, called on every
 * thread row; the first feature that answers wins.
 */
export interface ThreadChip { id: string; order?: number; useChip(conversationId: string): { label: string; title: string; tone?: "working" | "problem" | "done" } | null }
export const threadChips = defineSlot<ThreadChip>("thread row chip");

/**
 * A quiet mark at a bot row's end from a feature (a cloud bot's cloud and its machine's state), beside
 * the pin. `useMark` is a hook, called on every bot row; every mark that answers is drawn.
 */
export interface RowMark { id: string; order?: number; useMark(chat: CrewChat): { label: string; node: ReactNode } | null }
export const rowMarks = defineSlot<RowMark>("sidebar row mark");
