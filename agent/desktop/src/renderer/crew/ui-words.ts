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
    previous: t("ui.previous"), next: t("ui.next"), download: t("ui.download"), allItems: t("ui.allItems"),
    previousMonth: t("ui.previousMonth"), nextMonth: t("ui.nextMonth"), today: t("ui.today"), clear: t("ui.clear"),
    chooseDate: t("ui.chooseDate"), chooseTime: t("ui.chooseTime"), time: t("ui.time"), invalidTime: t("ui.invalidTime"),
    position: (index, count) => t("ui.position", { index, count }),
    credits: (amount, value) => t("ui.credits", { amount, count: value }),
  }), [t, locale]);
}
