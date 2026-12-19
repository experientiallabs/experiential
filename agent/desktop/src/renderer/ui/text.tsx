import { createContext, useContext } from "react";

/**
 * Every word the ui layer shows by itself. English by default; Crew provides its translated pack once at
 * its root (`<UiText.Provider value={...}>`, built from its locale keys) so no screen that adopts a ui
 * component brings hard-coded English back.
 */
export interface UiWords {
  cancel: string; close: string; dismiss: string; undo: string; more: string; details: string;
  decline: string; allowOnce: string; allowForChat: string; moreWaysToAllow: string;
  previous: string; next: string; download: string; allItems: string;
  /** The date and time fields: month steps, quick actions, empty-field prompts and the typed time. */
  previousMonth: string; nextMonth: string; today: string; clear: string; chooseDate: string; chooseTime: string; time: string; invalidTime: string;
  /** "2 of 5". */
  position(index: number, count: number): string;
  /** "1 credit", "2,000 credits"; `amount` is already formatted. */
  credits(amount: string, value: number): string;
}

export const englishUiWords: UiWords = {
  cancel: "Cancel", close: "Close", dismiss: "Dismiss", undo: "Undo", more: "More", details: "Details",
  decline: "Decline", allowOnce: "Allow once", allowForChat: "Allow for this chat", moreWaysToAllow: "More ways to allow",
  previous: "Previous", next: "Next", download: "Download", allItems: "All items",
  previousMonth: "Previous month", nextMonth: "Next month", today: "Today", clear: "Clear", chooseDate: "Choose a date", chooseTime: "Choose a time",
  time: "Time", invalidTime: "Enter a time like 09:30",
  position: (index, count) => `${index} of ${count}`,
  credits: (amount, value) => `${amount} ${value === 1 ? "credit" : "credits"}`,
};

export const UiText = createContext<UiWords>(englishUiWords);
export function useUiText(): UiWords { return useContext(UiText); }
