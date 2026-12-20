/** Every word the ui layer shows by itself, in one place so no component hard-codes its own copy. */
export interface UiWords {
  details: string; decline: string; allowOnce: string; allowForChat: string; moreWaysToAllow: string;
  /** "2 of 5". */
  position(index: number, count: number): string;
  /** "1 credit", "2,000 credits"; `amount` is already formatted. */
  credits(amount: string, value: number): string;
  /** The model picker (`components/ModelPicker`). */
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

export const uiWords: UiWords = {
  details: "Details",
  decline: "Decline", allowOnce: "Allow once", allowForChat: "Allow for this chat", moreWaysToAllow: "More ways to allow",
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
