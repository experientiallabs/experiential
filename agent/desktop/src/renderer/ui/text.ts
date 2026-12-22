import { t } from "../locale/use-locale.js";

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

/** The layer's words in the window's language. */
export function uiWords(): UiWords {
  return {
    details: t("ui.details"), decline: t("ui.decline"), allowOnce: t("ui.allowOnce"), allowForChat: t("ui.allowForChat"), moreWaysToAllow: t("ui.moreWays"),
    position: (index, count) => t("ui.position", { index, count }),
    credits: (amount, value) => t("ui.credits", { amount, count: value }),
    models: {
      choose: (name) => t("ui.model.choose", { name }), none: t("ui.model.none"), dialog: t("ui.model.dialog"), search: t("ui.model.search"), list: t("ui.model.list"),
      promotional: t("ui.model.promotional"), current: t("ui.model.current"), all: t("ui.model.all"),
      noMatches: t("ui.model.noMatches"), noPromotions: t("ui.model.noPromotions"), loadingPromotions: t("ui.model.loadingPromotions"), partialPromotions: t("ui.model.partialPromotions"),
      context: (amount) => t("ui.model.context", { amount }),
      rates: (input, output, upTo) => t(upTo ? "ui.model.ratesUpTo" : "ui.model.rates", { input, output }),
      ratesTitle: t("ui.model.ratesTitle"),
      role: { small: t("ui.model.small"), medium: t("ui.model.medium"), large: t("ui.model.large") },
    },
  };
}
