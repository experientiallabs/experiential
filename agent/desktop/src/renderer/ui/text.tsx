import { createContext, useContext } from "react";

/**
 * Every word the ui layer shows by itself. English by default; Crew provides its translated pack once at
 * its root (`<UiText.Provider value={...}>`, built from its locale keys) so no screen that adopts a ui
 * component brings hard-coded English back.
 */
export interface UiWords {
  cancel: string; close: string; dismiss: string; undo: string; more: string; details: string;
  decline: string; allowOnce: string; allowForChat: string; moreWaysToAllow: string;
  previous: string; next: string; download: string; allItems: string; zoomIn: string; zoomOut: string;
  /** The date and time fields: month steps, quick actions, empty-field prompts and the typed time. */
  previousMonth: string; nextMonth: string; today: string; clear: string; chooseDate: string; chooseTime: string; time: string; invalidTime: string;
  /** "2 of 5". */
  position(index: number, count: number): string;
  /** "1 credit", "2,000 credits"; `amount` is already formatted. */
  credits(amount: string, value: number): string;
  /** The model picker (`components/ModelPicker`), the one picker in both variants. */
  models: ModelPickerWords;
}

export interface ModelPickerWords {
  /** The trigger's accessible name: "Choose model, GPT-6 Sol". */
  choose(name: string): string;
  none: string; dialog: string; search: string; list: string; promotional: string; current: string; all: string;
  noMatches: string; noPromotions: string; loadingPromotions: string; partialPromotions: string;
  /** "400K context"; `amount` is already formatted. */
  context(amount: string): string;
  /** "200 / 800 credits per 1M tokens" (input / output); `upTo` when the plan may cost less. */
  rates(input: string, output: string, upTo: boolean): string;
  /** The title on the rates: which figure is input and which is output. */
  ratesTitle: string;
  /** The muted note on the model a default alias serves. */
  role: { small: string; medium: string; large: string };
}

export const englishUiWords: UiWords = {
  cancel: "Cancel", close: "Close", dismiss: "Dismiss", undo: "Undo", more: "More", details: "Details",
  decline: "Decline", allowOnce: "Allow once", allowForChat: "Allow for this chat", moreWaysToAllow: "More ways to allow",
  previous: "Previous", next: "Next", download: "Download", allItems: "All items", zoomIn: "Zoom in", zoomOut: "Zoom out",
  previousMonth: "Previous month", nextMonth: "Next month", today: "Today", clear: "Clear", chooseDate: "Choose a date", chooseTime: "Choose a time",
  time: "Time", invalidTime: "Enter a time like 09:30",
  position: (index, count) => `${index} of ${count}`,
  credits: (amount, value) => `${amount} ${value === 1 ? "credit" : "credits"}`,
  models: {
    choose: (name) => `Choose model, ${name}`, none: "No models available", dialog: "Choose a model", search: "Search models", list: "Available models",
    promotional: "Promotional", current: "Current", all: "Models",
    noMatches: "No matching models", noPromotions: "No matching promotional models", loadingPromotions: "Loading promotions", partialPromotions: "Some promotion details are unavailable.",
    context: (amount) => `${amount} context`,
    rates: (input, output, upTo) => `${upTo ? "Up to " : ""}${input} / ${output} credits per 1M tokens`,
    ratesTitle: "Input / output",
    role: { small: "Small default", medium: "Medium default", large: "Large default" },
  },
};

export const UiText = createContext<UiWords>(englishUiWords);
export function useUiText(): UiWords { return useContext(UiText); }
