import type { SettingsWords } from "../components/SettingsDialog.js";
import { t } from "./locales/use-locale.js";

/** The settings sheet's own words in the window's language. */
export function settingsWords(): SettingsWords {
  return {
    title: t("settings.title"), search: t("settings.search"), noMatch: (query) => t("settings.noMatch", { query }), clear: t("settings.clear"),
    advanced: t("settings.advanced"), advancedHint: t("settings.advancedHint"), advancedTag: t("settings.advancedTag"),
    sections: { general: t("settings.general"), account: t("settings.account"), connectors: t("settings.connectors"), skills: t("settings.skills"), archived: t("settings.archived"), about: t("settings.about") },
  };
}
