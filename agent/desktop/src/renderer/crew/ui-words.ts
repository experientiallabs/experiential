import { useMemo } from "react";
import type { UiWords } from "../ui/index.js";
import { currentLocale, useT } from "./locales/use-locale.js";

/** The shared ui layer's words in the window's language, for Crew's root `UiText.Provider`. */
export function useCrewUiWords(): UiWords {
  const t = useT();
  const locale = currentLocale();
  return useMemo(() => ({
    cancel: t("common.cancel"), close: t("ui.close"), dismiss: t("ui.dismiss"), undo: t("ui.undo"), more: t("ui.more"), details: t("ui.details"),
    decline: t("ui.decline"), allowOnce: t("ui.allowOnce"), allowForChat: t("ui.allowForChat"), moreWaysToAllow: t("ui.moreWays"),
    previous: t("ui.previous"), next: t("ui.next"), download: t("ui.download"), allItems: t("ui.allItems"), zoomIn: t("ui.zoomIn"), zoomOut: t("ui.zoomOut"),
    previousMonth: t("ui.previousMonth"), nextMonth: t("ui.nextMonth"), today: t("ui.today"), clear: t("ui.clear"),
    chooseDate: t("ui.chooseDate"), chooseTime: t("ui.chooseTime"), time: t("ui.time"), invalidTime: t("ui.invalidTime"),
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
  }), [t, locale]);
}
