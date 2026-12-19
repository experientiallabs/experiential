import type { SettingsPageSpec } from "../components/settings-pages.js";
import { t } from "./locales/use-locale.js";

/**
 * Crew's settings, grouped into a few pages under nav headings instead of one entry per feature.
 * Built-in section ids are plain (`general`); a feature's section is `crew-<its id>`. A section no
 * page names still gets its own entry at the end of the nav.
 */
export function crewSettingsPages(): SettingsPageSpec[] {
  const app = t("shellui.nav.app"), bots = t("shellui.nav.bots"), connections = t("shellui.nav.connections"), usage = t("shellui.nav.usageGroup"), advanced = t("shellui.nav.advanced");
  return [
    { id: "page-general", label: t("settings.general"), group: app, parts: ["general", "crew-appearance", "crew-language", "crew-system"],
      // Crew's theme, chat and window rows extend the sheet's own Appearance row.
      continues: ["crew-appearance"] },
    { id: "page-account", label: t("settings.account"), group: app, parts: ["account", "about"] },
    { id: "page-notifications", label: t("section.notifications"), group: app, parts: ["crew-notifications", "crew-updates"] },
    { id: "page-chat", label: t("chatui.settings.section"), group: bots, parts: ["crew-chat", "crew-turns", "crew-rooms", "crew-board", "crew-workflows"] },
    { id: "page-memory", label: t("shellui.nav.memorySkills"), group: bots, parts: ["crew-about-you", "crew-memory", "skills", "crew-skills", "crew-meetings-calendar"],
      // Skill learning's rows belong to the Skills section: one concept, one place.
      continues: ["crew-skills"] },
    { id: "page-voice", label: t("shellui.nav.voiceMedia"), group: bots, parts: ["crew-voice", "crew-media"] },
    { id: "page-computer", label: t("shellui.nav.computerBrowser"), group: bots, parts: ["crew-computer", "crew-commands", "crew-bot-browser", "crew-sandbox-desktop", "crew-tools"] },
    { id: "page-connectors", label: t("settings.connectors"), group: connections, parts: ["connectors", "crew-plugins"] },
    { id: "page-sharing", label: t("sharing.tab.label"), group: connections, parts: ["crew-share"] },
    { id: "page-usage", label: t("shellui.nav.usage"), group: usage, parts: ["crew-spending", "crew-insights"] },
    { id: "page-privacy", label: t("shellui.nav.privacy"), group: usage, parts: ["crew-secrets", "crew-backup", "crew-storage"] },
    { id: "page-help", label: t("tour.help"), group: advanced, parts: ["crew-help"] },
    { id: "page-diagnostics", label: t("section.diagnostics"), group: advanced, parts: ["crew-diagnostics"] },
  ];
}
