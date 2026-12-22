import type { CrewBot, CrewChannel, CrewChat } from "../../../../shared.js";
import { t } from "../../locales/use-locale.js";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { composerAccessories } from "../../slots/composer.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { settingsSections } from "../../slots/settings.js";
import type { ProfileTab, SettingsSectionEntry } from "../../slots/types.js";
import { problemOf, shell } from "./api.js";
import { ShellBridge } from "./bridge.js";
import { ShellLinks } from "./links.js";
import { BotUsageTab, ChannelAlertsTab, HeldRow } from "./chat-controls.js";
import { BotHistoryTab, BotVaultTab } from "./bot-tabs.js";
import { LoginRequestCard } from "./login-card.js";
import { Onboarding } from "./onboarding.js";
import { DiagnosticsSettings } from "./settings-diagnostics.js";
import { NotificationSettings } from "./settings-notifications.js";
import { SecretsSettings } from "./settings-secrets.js";
import { SpendingSettings } from "./settings-spending.js";
import { LanguageSettings, NameSettings, PauseSettings, SystemSettings } from "./settings-system.js";
import "./inbox-logins.js";

/** An entry whose label is read when drawn, so it follows the window's language. */
function labeled<E extends { label: string }>(key: string, entry: Omit<E, "label">): E {
  return Object.defineProperty(entry, "label", { get: () => t(key), enumerable: true }) as E;
}

overlays.register({ id: "shell-bridge", order: 0, render: (view) => <ShellBridge view={view} /> });
overlays.register({ id: "shell-links", order: 0, render: (view) => <ShellLinks view={view} /> });
overlays.register({ id: "shell-onboarding", order: 1, render: (view) => <Onboarding view={view} /> });

settingsSections.register(labeled<SettingsSectionEntry>("section.notifications", { id: "notifications", rows: () => (["notifications.enabled","notifications.sound","notifications.test","notifications.done","notifications.needsYou","notifications.failed","notifications.spend","notifications.perChat"] as const).map((key) => t(key)), order: 10, render: (view) => <NotificationSettings view={view} /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.spending", { id: "spending", rows: () => (["spend.appCap","spend.byBot","spend.runs","spend.export"] as const).map((key) => t(key)), order: 11, render: (view) => <SpendingSettings view={view} /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.secrets", { id: "secrets", rows: () => (["secrets.title","secrets.import","secrets.add","logins.title","logins.add"] as const).map((key) => t(key)), order: 12, render: (view) => <SecretsSettings view={view} /> }));
// S-073: a bot's request_login card, saving into the login vault.
messageRenderers.register(toolRenderer({ id: "shell-request-login", tool: "request_login",
  render: ({ tool, running, view }) => <LoginRequestCard tool={tool} running={running} conversationId={view.conversationId} botName={view.bot?.name ?? view.channel?.name ?? ""} /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.system", { id: "system", rows: () => (["system.openAtLogin","system.tray","system.closeToTray","system.keepAwake","system.onBattery"] as const).map((key) => t(key)), order: 13, render: () => <SystemSettings /> }));
settingsSections.register(labeled<SettingsSectionEntry>("system.name", { id: "name", rows: () => [t("system.name")], order: 13, render: () => <NameSettings /> }));
settingsSections.register(labeled<SettingsSectionEntry>("system.bots", { id: "pause", rows: () => [t("system.pauseAll")], order: 15, render: () => <PauseSettings /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.language", { id: "language", rows: () => (["language.title"] as const).map((key) => t(key)), order: 14, render: () => <LanguageSettings /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.diagnostics", { id: "diagnostics", advanced: true, rows: () => [...(["diagnostics.report","diagnostics.data","diagnostics.log","diagnostics.version"] as const).map((key) => t(key)), t("roster.reports.title")], order: 90, render: () => <DiagnosticsSettings /> }));

profileTabs.register(labeled<ProfileTab>("tab.usage", { id: "shell-usage", order: 82, appliesTo: ["bot"], place: "settings", render: ({ bot }) => bot ? <BotUsageTab bot={bot} /> : null }));
profileTabs.register(labeled<ProfileTab>("roster.vault.tab", { id: "shell-vault", order: 83, appliesTo: ["bot"], place: "settings", keywords: () => [t("roster.vault.secrets"), t("roster.vault.logins")], render: ({ bot }) => bot ? <BotVaultTab bot={bot} /> : null }));
profileTabs.register(labeled<ProfileTab>("roster.history.tab", { id: "shell-history", order: 84, appliesTo: ["bot"], place: "settings", render: ({ bot, view }) => bot ? <BotHistoryTab bot={bot} view={view} /> : null }));
profileTabs.register(labeled<ProfileTab>("tab.usage", { id: "shell-alerts", order: 80, appliesTo: ["channel"], place: "settings", render: ({ channel }) => channel ? <ChannelAlertsTab channel={channel} /> : null }));

composerAccessories.register({ id: "shell-held", order: 5, render: ({ chat, view }) => <HeldRow chat={chat} view={view} /> });

const chatOf = (record: CrewBot | CrewChannel): CrewChat => ({ kind: "leadId" in record ? "channel" : "bot", id: record.id });
// Pause bot and Pause every bot are the sidebar's own items (sidebar/menus.ts): one pause state, the roster's.
chatMenuItems.register({ id: "shell-copy-link", order: 70, group: "share", get label() { return t("link.copy"); }, appliesTo: ["bot", "channel"],
  run: (record, view) => void shell.copyLink(chatOf(record)).catch((error) => view.report(problemOf(error))) });
