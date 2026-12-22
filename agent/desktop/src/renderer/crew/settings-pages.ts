import type { SettingsPageSpec } from "../components/settings-pages.js";
import { t } from "./locales/use-locale.js";

/**
 * Crew's settings, grouped into a few pages under nav headings instead of one entry per feature.
 * Built-in section ids are plain (`general`); a feature's section is `crew-<its id>`. A section no
 * page names still gets its own entry at the end of the nav. Each setting lives on one page.
 */
export function crewSettingsPages(): SettingsPageSpec[] {
  const app = t("shellui.nav.app"), bots = t("shellui.nav.bots"), connections = t("shellui.nav.connections"), usage = t("shellui.nav.usageGroup"), help = t("shellui.nav.helpGroup");
  return [
    // One page in one voice: the basics first (appearance, language, your name), then theme, chats, keyboard, startup and power.
    { id: "page-general", label: t("settings.general"), group: app, parts: ["general", "crew-discovery", "crew-language", "crew-name", "crew-appearance", "crew-system"],
      continues: ["crew-discovery", "crew-language", "crew-name", "crew-appearance", "crew-system"] },
    { id: "page-account", label: t("settings.account"), group: app, parts: ["account"] },
    { id: "page-notifications", label: t("section.notifications"), group: app, parts: ["crew-notifications"] },
    { id: "page-chat", label: t("chatui.settings.section"), group: bots, parts: ["crew-chat", "crew-turns", "crew-rooms", "crew-board", "crew-workflows", "crew-pause"] },
    // What every new bot starts with, beside the bots' chat settings.
    { id: "page-new-bots", label: t("roster.defaults.section"), group: bots, parts: ["crew-bot-defaults"] },
    { id: "page-memory", label: t("shellui.nav.memorySkills"), group: bots, parts: ["crew-about-you", "crew-memory", "skills", "crew-skills"],
      // Skill learning's rows belong to the Skills section: one concept, one place.
      continues: ["crew-skills"] },
    { id: "page-voice", label: t("shellui.nav.voiceMedia"), group: bots, parts: ["crew-voice", "crew-media"] },
    { id: "page-computer", label: t("shellui.nav.computerBrowser"), group: bots, parts: ["crew-computer", "crew-commands", "crew-bot-browser", "crew-sandbox-desktop"] },
    // A meeting calendar is a connected account, so it sits with the connectors.
    { id: "page-connectors", label: t("settings.connectors"), group: connections, parts: ["connectors", "crew-meetings-calendar"] },
    { id: "page-plugins", label: t("sharing.plugins.section"), group: connections, parts: ["crew-plugins"] },
    { id: "page-sharing", label: t("sharing.tab.label"), group: connections, parts: ["crew-share"] },
    { id: "page-usage", label: t("shellui.nav.usage"), group: usage, parts: ["crew-spending", "crew-insights"] },
    { id: "page-privacy", label: t("shellui.nav.privacy"), group: usage, parts: ["crew-secrets", "crew-backup", "crew-storage"] },
    { id: "page-setup", label: t("setup.section"), group: usage, parts: ["crew-setup"] },
    { id: "page-help", label: t("tour.help"), group: help, parts: ["crew-help"] },
    // Version, updates, release notes and legal: one About page, never under Account.
    { id: "page-about", label: t("settings.about"), group: help, parts: ["about", "crew-updates", "crew-about-links"] },
    { id: "page-diagnostics", label: t("section.diagnostics"), group: help, parts: ["crew-diagnostics"] },
  ];
}
