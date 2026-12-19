/**
 * Tabs in the terminal UI, the parts with no terminal in them: what a tab shows in the tab bar,
 * moving between tabs, and the key bindings.
 */

import { basename } from "node:path";
import { truncateToWidth, visibleWidth } from "@earendil-works/pi-tui";

/** The most tabs open at once (Alt+1 .. Alt+9 reach each). */
export const MAX_TABS = 9;

/** What a tab is doing. */
export type TabActivity = "idle" | "working" | "approval";

/** What the tab bar shows about one tab. */
export interface TabView {
  title: string;
  activity: TabActivity;
  /** It finished or said something since you last looked at it. */
  unread: boolean;
  /** Its last run was cut short when exp-code closed; it was not run again. */
  interrupted: boolean;
  kind: "chat" | "cron";
  active: boolean;
}

/** The keys of the tabs, as `matchesKey` names them, and as `/hotkeys` and `/help` show them. */
export const TAB_KEYS = {
  new: "alt+t",
  close: "alt+w",
  next: "alt+.",
  previous: "alt+,",
  jump: ["alt+1", "alt+2", "alt+3", "alt+4", "alt+5", "alt+6", "alt+7", "alt+8", "alt+9"]
} as const;

/** The `/hotkeys` rows of the tabs. */
export const TAB_HOTKEY_ROWS = [
  { key: "Alt+T", action: "Open a new tab (its own session; also /tabs new)" },
  { key: "Alt+W", action: "Close the current tab (also /tabs close)" },
  { key: "Alt+. / Alt+,", action: "Next / previous tab" },
  { key: "Alt+1..9", action: "Go to tab 1 to 9" }
];

/** The sign before a tab's title: working, waiting for your answer, interrupted, unread. */
export function tabMarker(view: Pick<TabView, "activity" | "unread" | "interrupted">): string {
  if (view.activity === "approval") return "?";
  if (view.activity === "working") return "*";
  if (view.interrupted) return "!";
  if (view.unread) return "+";
  return "";
}

/** A tab's state in words, for `/tabs`. */
export function describeActivity(view: Pick<TabView, "activity" | "unread" | "interrupted">): string {
  if (view.activity === "approval") return "waiting for your answer";
  if (view.activity === "working") return "working";
  if (view.interrupted) return "interrupted (not run again)";
  if (view.unread) return "new output";
  return "idle";
}

/** One label of the bar: ` 2 *fix tests `. */
export function tabLabel(view: TabView, index: number, maxTitle = 22): string {
  const chars = [...view.title];
  const title = visibleWidth(view.title) <= maxTitle ? view.title : `${chars.slice(0, Math.max(1, maxTitle - 1)).join("")}…`;
  return ` ${index + 1} ${tabMarker(view)}${title} `;
}

/** A styler for the bar's parts (the terminal theme, or none in tests). */
export interface TabBarStyle {
  active: (text: string) => string;
  inactive: (text: string) => string;
  attention: (text: string) => string;
  dim: (text: string) => string;
}

const PLAIN: TabBarStyle = { active: (text) => `[${text}]`, inactive: (text) => text, attention: (text) => text, dim: (text) => text };

/**
 * The tab bar as one line at most `width` wide. Titles shrink first; when the tabs still do not fit,
 * the tabs around the active one are kept and the rest are counted (`+2`).
 */
export function renderTabBar(views: TabView[], width: number, style: TabBarStyle = PLAIN): string {
  if (views.length === 0 || width <= 0) return "";
  const hint = " Alt+T new · Alt+./, switch";
  for (const maxTitle of [22, 14, 8, 3]) {
    const labels = views.map((view, index) => tabLabel(view, index, maxTitle));
    const total = labels.reduce((sum, label) => sum + visibleWidth(label) + 1, 0);
    if (total <= width) {
      const line = views.map((view, index) => paint(view, labels[index]!, style)).join(" ");
      return total + visibleWidth(hint) <= width ? line + style.dim(hint) : line;
    }
  }
  // Too many tabs for the width: keep a window around the active one.
  const active = Math.max(0, views.findIndex((view) => view.active));
  const labels = views.map((view, index) => tabLabel(view, index, 3));
  let start = active;
  let end = active + 1;
  const used = () => labels.slice(start, end).reduce((sum, label) => sum + visibleWidth(label) + 1, 0) + 8;
  for (let grew = true; grew; ) {
    grew = false;
    if (end < views.length && used() + visibleWidth(labels[end]!) + 1 <= width) {
      end += 1;
      grew = true;
    } else if (start > 0 && used() + visibleWidth(labels[start - 1]!) + 1 <= width) {
      start -= 1;
      grew = true;
    }
  }
  const parts = views.slice(start, end).map((view, offset) => paint(view, labels[start + offset]!, style));
  const before = start > 0 ? style.dim(`+${start} `) : "";
  const after = end < views.length ? style.dim(` +${views.length - end}`) : "";
  return truncateToWidth(before + parts.join(" ") + after, width, "");
}

function paint(view: TabView, label: string, style: TabBarStyle): string {
  if (view.active) return style.active(label);
  if (view.activity === "approval" || view.interrupted) return style.attention(label);
  return style.inactive(label);
}

/** The index `step` tabs away from `index`, wrapping around. */
export function stepIndex(index: number, count: number, step: number): number {
  if (count === 0) return 0;
  return (((index + step) % count) + count) % count;
}

/** A tab's title: its session's name, else its first message, else "new"; a folder other than the launch folder is named first. */
export function tabTitle(input: { sessionName?: string; firstMessage?: string; stored?: string; cwd: string; launchCwd: string; kind?: "chat" | "cron" }): string {
  if (input.kind === "cron") return input.sessionName ?? "crons";
  const text = (input.sessionName ?? input.firstMessage ?? input.stored ?? "new").replace(/\s+/g, " ").trim() || "new";
  const short = text.length > 40 ? `${text.slice(0, 39)}…` : text;
  return input.cwd === input.launchCwd ? short : `${basename(input.cwd)}: ${short}`;
}

/** The first user message's text in a transcript, if any. */
export function firstUserText(messages: readonly unknown[]): string | undefined {
  for (const message of messages) {
    const entry = message as { role?: string; content?: unknown };
    if (entry.role !== "user") continue;
    if (typeof entry.content === "string") return entry.content;
    if (Array.isArray(entry.content)) {
      const text = entry.content
        .filter((part): part is { type: "text"; text: string } => (part as { type?: string }).type === "text")
        .map((part) => part.text)
        .join(" ");
      if (text.trim() !== "") return text;
    }
  }
  return undefined;
}
