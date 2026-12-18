import type { CrewBot, CrewChannel, CrewChat } from "../../../../shared.js";
import { t } from "../../locales/use-locale.js";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { composerAccessories } from "../../slots/composer.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import type { ProfileTab, SettingsSectionEntry } from "../../slots/types.js";
import { extensionOf } from "../../view.js";
import { lastShellStatus, problemOf, shell } from "./api.js";
import { ShellBridge } from "./bridge.js";
import { ShellLinks } from "./links.js";
import { BotUsageTab, ChannelAlertsTab, HeldRow } from "./chat-controls.js";
import { Onboarding } from "./onboarding.js";
import { DiagnosticsSettings } from "./settings-diagnostics.js";
import { NotificationSettings } from "./settings-notifications.js";
import { SecretsSettings } from "./settings-secrets.js";
import { SpendingSettings } from "./settings-spending.js";
import { LanguageSettings, SystemSettings } from "./settings-system.js";

/** An entry whose label is read when drawn, so it follows the window's language. */
function labeled<E extends { label: string }>(key: string, entry: Omit<E, "label">): E {
  return Object.defineProperty(entry, "label", { get: () => t(key), enumerable: true }) as E;
}

overlays.register({ id: "shell-bridge", order: 0, render: (view) => <ShellBridge view={view} /> });
overlays.register({ id: "shell-links", order: 0, render: (view) => <ShellLinks view={view} /> });
overlays.register({ id: "shell-onboarding", order: 1, render: (view) => <Onboarding view={view} /> });

settingsSections.register(labeled<SettingsSectionEntry>("section.notifications", { id: "notifications", rows: () => (["notifications.enabled","notifications.sound","notifications.sendTest","notifications.done","notifications.needsYou","notifications.failed","notifications.spend","notifications.perChat","notifications.recent"] as const).map((key) => t(key)), order: 10, render: (view) => <NotificationSettings view={view} /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.spending", { id: "spending", rows: () => (["spend.appCap","spend.byBot","spend.runs","spend.export"] as const).map((key) => t(key)), order: 11, render: (view) => <SpendingSettings view={view} /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.secrets", { id: "secrets", rows: () => (["secrets.title","secrets.import","secrets.add"] as const).map((key) => t(key)), order: 12, render: (view) => <SecretsSettings view={view} /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.system", { id: "system", rows: () => (["system.openAtLogin","system.tray","system.closeToTray","system.keepAwake","system.onBattery","system.pauseAll","system.name"] as const).map((key) => t(key)), order: 13, render: () => <SystemSettings /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.language", { id: "language", rows: () => (["language.title"] as const).map((key) => t(key)), order: 14, render: () => <LanguageSettings /> }));
settingsSections.register(labeled<SettingsSectionEntry>("section.diagnostics", { id: "diagnostics", advanced: true, rows: () => (["diagnostics.report","diagnostics.data","diagnostics.log","diagnostics.version"] as const).map((key) => t(key)), order: 90, render: () => <DiagnosticsSettings /> }));

profileTabs.register(labeled<ProfileTab>("tab.usage", { id: "shell-usage", order: 80, appliesTo: ["bot"], render: ({ bot }) => bot ? <BotUsageTab bot={bot} /> : null }));
profileTabs.register(labeled<ProfileTab>("tab.usage", { id: "shell-alerts", order: 80, appliesTo: ["channel"], render: ({ channel }) => channel ? <ChannelAlertsTab channel={channel} /> : null }));

composerAccessories.register({ id: "shell-held", order: 5, render: ({ chat, view }) => <HeldRow chat={chat} view={view} /> });

const paused = (record: CrewBot | CrewChannel) => extensionOf<{ paused?: boolean }>(record, "shell")?.paused === true;
const chatOf = (record: CrewBot | CrewChannel): CrewChat => ({ kind: "leadId" in record ? "channel" : "bot", id: record.id });
chatMenuItems.register({ id: "shell-pause", order: 60, get label() { return t("pause.menuPause"); }, appliesTo: ["bot"], hidden: paused,
  run: (record, view) => void shell.setPaused(record.id, true).catch((error) => view.report(problemOf(error))) });
chatMenuItems.register({ id: "shell-resume", order: 60, get label() { return t("pause.menuResume"); }, appliesTo: ["bot"], hidden: (record) => !paused(record),
  run: (record, view) => void shell.setPaused(record.id, false).catch((error) => view.report(problemOf(error))) });
const allPaused = () => lastShellStatus()?.settings.pausedAll === true;
chatMenuItems.register({ id: "shell-pause-all", order: 61, get label() { return allPaused() ? t("tray.resumeAll") : t("pause.menuPauseAll"); }, appliesTo: ["bot"],
  run: (_record, view) => void shell.setPausedAll(!allPaused()).catch((error) => view.report(problemOf(error))) });
chatMenuItems.register({ id: "shell-copy-link", order: 70, get label() { return t("link.copy"); }, appliesTo: ["bot", "channel"],
  run: (record, view) => void shell.copyLink(chatOf(record)).catch((error) => view.report(problemOf(error))) });
