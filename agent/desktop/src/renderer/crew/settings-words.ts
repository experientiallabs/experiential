import type { SettingsWords } from "../components/SettingsDialog.js";
import { englishSheetText, type SheetText } from "../components/settings-text.js";
import { englishAccountText, type AccountText } from "../components/account-text.js";
import { t } from "./locales/use-locale.js";

/** The settings sheet's own words in the window's language. */
export function settingsWords(): SettingsWords {
  return {
    title: t("settings.title"), search: t("settings.search"), noMatch: (query) => t("settings.noMatch", { query }), clear: t("settings.clear"),
    advanced: t("settings.advanced"), advancedHint: t("settings.advancedHint"), advancedTag: t("settings.advancedTag"),
    sections: { general: t("settings.general"), account: t("settings.account"), connectors: t("settings.connectors"), skills: t("settings.skills"), archived: t("settings.archived"), about: t("settings.about") },
    // Every word inside the built-in sections, from the shell's pack (keys `shellui.sheet.<name>`).
    text: Object.fromEntries(Object.keys(englishSheetText).map((key) => [key, t(`shellui.sheet.${key}`)])) as SheetText,
  };
}

/** The sidebar account footer's words in the window's language (keys `shellui.account.<name>`). */
export function accountWords(): AccountText {
  return Object.fromEntries(Object.keys(englishAccountText).map((key) => [key, t(`shellui.account.${key}`)])) as AccountText;
}
