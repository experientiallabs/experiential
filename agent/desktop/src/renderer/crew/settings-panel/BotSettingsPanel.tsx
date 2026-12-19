import { Fragment, useState, type ReactNode } from "react";
import type { ConnectorStatus, Conversation, CrewBot, SkillRef } from "../../../shared.js";
import { APPROVAL_LEVEL_LABELS } from "../../../crew-chat-cards-types.js";
import { useModelName } from "../../components/ModelPicker.js";
import { SaverProvider, useSaver } from "./controls.js";
import { CheckSection } from "./CheckAndChief.js";
import { IdentitySection } from "./IdentityInstructions.js";
import { InstructionsSection, replyStyleLabel } from "./Instructions.js";
import { OverviewSection } from "./Overview.js";
import { ModelSection } from "./ModelSection.js";
import { EveryBotSection, FolderSection, LimitsSection, ManageSection, PermissionsSection, useCrewSettings } from "./OtherSections.js";
import { t, useT } from "../locales/use-locale.js";
import { settingsSections, type SettingsSectionId } from "./sections.js";
import { mergeSections, SectionedSettings, type SettingsPageSpec, type SettingsSpec } from "./Sectioned.js";
import { Connectors, Skills } from "../CrewProfile.js";
import { profilePages } from "../slots/profile-tabs.js";
import { useCrewView } from "../view.js";

/** The short value shown beside a closed section, like the row of a list. */
function useSummaries(bot: CrewBot, defaultLimit: number | null, rules: string | undefined): Partial<Record<SettingsSectionId, string>> {
  const t = useT();
  const name = useModelName();
  const folder = bot.settings.folder;
  return {
    overview: "",
    identity: bot.role,
    instructions: replyStyleLabel(bot.settings.replyStyle),
    model: name(bot.model),
    check: bot.settings.checkWork.enabled ? t("shellui.common.on") : t("shellui.common.off"),
    permissions: APPROVAL_LEVEL_LABELS[bot.settings.approval.level],
    folder: folder.kind === "private" ? t("shellui.settings.summary.private") : folder.path.split("/").filter(Boolean).pop() ?? folder.path,
    limits: bot.settings.threadLimit ? String(bot.settings.threadLimit) : defaultLimit ? t("shellui.settings.summary.defaultLimit", { count: defaultLimit }) : t("shellui.settings.summary.default"),
    "every-bot": rules === undefined ? "" : rules.trim() ? t("shellui.settings.summary.set") : t("shellui.settings.summary.none"),
    skills: "", apps: "",
    manage: bot.paused ? t("shellui.app.paused") : bot.hidden ? t("shellui.settings.summary.hidden") : "",
  };
}

function SectionStatus({ section }: { section: SettingsSectionId }) {
  const t = useT();
  const status = useSaver().status[section];
  const text = status?.state === "saving" ? t("shellui.settings.saving") : status?.state === "saved" ? t("shellui.settings.saved") : "";
  return <span className="crew-settings-status" role="status">{text}</span>;
}

/** Where each built-in section sits among the feature pages (Voice 16, Skills 18, Tools 20, Memory 24, Screen 40, API 80, Usage 82, Sharing 90). */
const ORDER: Record<SettingsSectionId, number> = {
  overview: 0, identity: 10, instructions: 12, model: 14, skills: 18, apps: 22, check: 50, permissions: 52, folder: 54, limits: 56, "every-bot": 95, manage: 999,
};

/**
 * A bot's settings in six pages instead of twenty sections: who it is, what it is told, the model,
 * what it can use, the rules it works under, and its usage and sharing.
 */
export function botPages(): SettingsPageSpec[] {
  return [
    { id: "page-profile", label: t("shellui.settings.page.profile"), sections: ["overview", "identity", "voice", "manage"] },
    { id: "page-instructions", label: t("shellui.settings.section.instructions"), sections: ["instructions", "every-bot"] },
    { id: "page-model", label: t("shellui.settings.section.model"), sections: ["model"] },
    { id: "page-abilities", label: t("shellui.settings.page.abilities"), sections: ["skills", "tools", "apps", "memory", "screen", "browser"] },
    { id: "page-rules", label: t("shellui.settings.page.rules"), sections: ["permissions", "check", "folder", "limits"] },
    { id: "page-usage", label: t("shellui.settings.page.usageSharing"), sections: ["shell-usage", "botapi", "share"] },
  ];
}

/** What a bot's settings need from the window beyond the bot: its connected apps and its skills. */
export interface BotSettingsExtras {
  conversation: Conversation | undefined;
  connectors: ConnectorStatus[];
  canRun: boolean;
  launch(skill: SkillRef): void;
  changed(problem?: string): void;
}

function Panel({ bot, section, close, extras }: { bot: CrewBot; section?: string; close(): void; extras: BotSettingsExtras }) {
  const t = useT();
  const view = useCrewView();
  const [settings, setSettings] = useCrewSettings();
  const defaultLimit = settings?.defaultThreadLimit ?? null;
  const summaries = useSummaries(bot, defaultLimit, settings?.rules);
  const [asked, setAsked] = useState<{ id: string; at: number } | null>(null);
  async function chiefChanged() { setSettings(await window.desktop.crew.settings()); }
  const openSection = (id: string) => setAsked({ id, at: Date.now() });

  const bodies: Record<SettingsSectionId, () => ReactNode> = {
    overview: () => <OverviewSection open={(id) => openSection(id)} close={close} />,
    identity: () => <IdentitySection />,
    instructions: () => <InstructionsSection />,
    model: () => <ModelSection keepWarmDefault={settings?.keepWarm ?? null} />,
    skills: () => <Skills conversationId={bot.conversationId} canRun={extras.canRun} launch={extras.launch} />,
    apps: () => <Connectors bot={bot} conversation={extras.conversation} rows={extras.connectors} changed={extras.changed} />,
    check: () => <CheckSection />,
    permissions: () => <PermissionsSection chiefId={settings ? settings.chiefId : undefined} chiefChanged={chiefChanged} />,
    folder: () => <FolderSection />,
    limits: () => <LimitsSection defaultLimit={defaultLimit} />,
    "every-bot": () => <EveryBotSection settings={settings} saved={setSettings} />,
    manage: () => <ManageSection close={close} />,
  };
  const chat = { kind: "bot" as const, id: bot.id };
  const sections = mergeSections([
    ...settingsSections.map((entry): SettingsSpec => ({ id: entry.id, label: entry.label, rows: entry.rows, keywords: entry.keywords, order: ORDER[entry.id],
      summary: summaries[entry.id], status: <SectionStatus section={entry.id} />, render: bodies[entry.id] })),
    // Every feature page of a bot that is not a panel tab or a work view (Voice, Tools, Memory, API, ...).
    ...profilePages("bot", "settings").map((entry): SettingsSpec => ({ id: entry.id, label: entry.label, rows: [], keywords: entry.keywords?.() ?? [], order: entry.order ?? 100,
      render: () => <Fragment key={entry.id}>{entry.render({ chat, bot, view })}</Fragment> })),
  ]);
  return <SectionedSettings title={t("shellui.settings.title", { name: bot.name })} sections={sections} pages={botPages()} close={close}
    section={asked?.id ?? section} key={asked?.at} />;
}

/**
 * A bot's settings in the right-hand panel: its own sections and every feature page that configures
 * it, in one list. Every field saves on its own as it changes; `section` opens one section. Remounts
 * per bot, so a search or a half-typed field never carries over.
 */
export function BotSettingsPanel({ bot, section, close, extras }: { bot: CrewBot; section?: string; close(): void; extras: BotSettingsExtras }) {
  return <SaverProvider key={bot.id} bot={bot}>
    <Panel key={bot.id} bot={bot} section={section} close={close} extras={extras} />
  </SaverProvider>;
}
