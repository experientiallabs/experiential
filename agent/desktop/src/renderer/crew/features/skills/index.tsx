import { BookOpen } from "lucide-react";
import { useState } from "react";
import { Select, SettingsRow, SettingsSection, Switch } from "../../../ui/index.js";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { paletteCommands } from "../../slots/palette.js";
import { t } from "../../locales/use-locale.js";
import { openProfileTab, profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { workspaceEntries } from "../../slots/workspace.js";
import type { SkillsSettings } from "../../../../main/crew-features/skills.js";
import { openFinder, problemText, skillsApi, useSkillsData } from "./api.js";
import { SkillFinder } from "./Finder.js";
import { ProposalCard } from "./ProposalCard.js";
import { SkillsTab } from "./SkillsTab.js";
import { ShareLearnedSetting } from "./ShareLearnedSetting.js";
import { t as translate, useT } from "../../locales/use-locale.js";

function SkillsSettings() {
  const t = useT();
  const { data, reload } = useSkillsData(() => skillsApi.settings(), []);
  const [problem, setProblem] = useState<string | null>(null);
  const [steps, setSteps] = useState<string | null>(null);
  const save = (change: Partial<SkillsSettings>) => void skillsApi.setSettings(change).then(() => { setProblem(null); reload(); }, (error) => setProblem(problemText(error)));
  const toggle = (id: string, label: string, detail: string, key: "proposalsAllowed" | "learnAutomatically", disabled = false) => <SettingsRow title={label} description={detail} controlId={id}>
    <Switch id={id} checked={data?.[key] ?? false} disabled={!data || disabled} onChange={(event) => save({ [key]: event.target.checked })} />
  </SettingsRow>;
  return <div className="skills-settings" aria-label={t("knowledge.skills.settings.label")} role="group">
    <SettingsSection>
      {toggle("skills-propose", t("knowledge.skills.settings.propose"), t("knowledge.skills.settings.proposeDetail"), "proposalsAllowed")}
      {toggle("skills-learn", t("knowledge.skills.settings.learn"), t("knowledge.skills.settings.learnDetail"), "learnAutomatically", data?.proposalsAllowed === false)}
      <SettingsRow title={t("knowledge.skills.settings.steps")} description={t("knowledge.skills.settings.stepsDetail")} controlId="skills-steps">
        <input id="skills-steps" type="number" min={3} max={100} className="skills-number" disabled={!data?.learnAutomatically}
          value={steps ?? String(data?.reviewSteps ?? 10)} onChange={(event) => setSteps(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter") event.currentTarget.blur(); }}
          onBlur={() => { if (steps !== null) { save({ reviewSteps: Number(steps) }); setSteps(null); } }} />
      </SettingsRow>
      <ShareLearnedSetting value={data?.shareLearned ?? "off"} disabled={!data || data.proposalsAllowed === false} save={(shareLearned) => save({ shareLearned })} />
      <SettingsRow title={t("roster.skills.teammates")} description={t("roster.skills.teammatesHint")} controlId="skills-teammates">
        <Select id="skills-teammates" label={t("roster.skills.teammates")} value={data?.teammateSkills ?? "ask"} disabled={!data || data.proposalsAllowed === false}
          options={[{ value: "yes", label: t("roster.skills.teammates.yes") }, { value: "ask", label: t("roster.skills.teammates.ask") }, { value: "no", label: t("roster.skills.teammates.no") }]}
          onChange={(teammateSkills) => save({ teammateSkills })} />
      </SettingsRow>
    </SettingsSection>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}

workspaceEntries.register({ id: "skills", order: 50, label: () => translate("knowledge.skills.finder.title"), description: () => translate("ui.wsSkills"), icon: <BookOpen size={16} />, open: () => openFinder() });
// Slot labels are read at render, so a getter follows the window's language.
profileTabs.register({ id: "skills", order: 18, get label() { return translate("crew.profile.skills"); }, appliesTo: ["bot", "channel"], place: "settings", render: ({ chat, bot, channel }) =>
  <SkillsTab key={`${chat.kind}:${chat.id}`} chat={chat} name={bot?.name ?? channel?.name ?? translate("knowledge.skills.tab.thisBot")} /> });
messageRenderers.register(toolRenderer({ id: "skills-propose", tool: "skill_propose", render: ({ tool }) => <ProposalCard tool={tool} /> }));
messageRenderers.register(toolRenderer({ id: "skills-manage", tool: "skill_manage", render: ({ tool }) => <ProposalCard tool={tool} /> }));
chatMenuItems.register({ id: "skills-save", order: 60, group: "share", get label() { return translate("knowledge.skills.menu.saveAsSkill"); }, appliesTo: ["bot", "channel"], run: async (record, view) => {
  const chat = { kind: "leadId" in record ? "channel" as const : "bot" as const, id: record.id };
  view.select(chat);
  setTimeout(() => openProfileTab("skills"), 50);
  const result = await skillsApi.learnNow(chat);
  if (!result.proposalId) view.report(result.notice);
} });
settingsSections.register({ id: "skills", get label() { return translate("knowledge.skills.settings.section"); },
  rows: () => [translate("knowledge.skills.settings.propose"), translate("knowledge.skills.settings.learn"), translate("roster.skills.teammates")], render: () => <SkillsSettings /> });
overlays.register({ id: "skill-finder", render: () => <SkillFinder /> });
paletteCommands.register({ id: "skills", order: 20, label: () => t("palette.skills"), keywords: () => [t("palette.skillsKeyword")], run: () => openFinder() });
