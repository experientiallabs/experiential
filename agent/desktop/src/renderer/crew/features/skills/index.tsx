import { useState } from "react";
import { Section } from "../../CrewSidebar.js";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { paletteCommands } from "../../slots/palette.js";
import { t } from "../../locales/use-locale.js";
import { openProfileTab, profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { sidebarSections } from "../../slots/sidebar.js";
import type { SkillsSettings } from "../../../../main/crew-features/skills.js";
import { openFinder, problemText, skillsApi, useSkillsData } from "./api.js";
import { SkillFinder } from "./Finder.js";
import { ProposalCard } from "./ProposalCard.js";
import { SkillsTab } from "./SkillsTab.js";
import { ShareLearnedSetting } from "./ShareLearnedSetting.js";

function SkillsSettings() {
  const { data, reload } = useSkillsData(() => skillsApi.settings(), []);
  const [problem, setProblem] = useState<string | null>(null);
  const [steps, setSteps] = useState<string | null>(null);
  const save = (change: Partial<SkillsSettings>) => void skillsApi.setSettings(change).then(() => { setProblem(null); reload(); }, (error) => setProblem(problemText(error)));
  const toggle = (label: string, detail: string, key: "proposalsAllowed" | "learnAutomatically", disabled = false) => <label className="skills-setting">
    <span><strong>{label}</strong><span>{detail}</span></span>
    <input type="checkbox" role="switch" className="skills-switch" checked={data?.[key] ?? false} disabled={!data || disabled} onChange={(event) => save({ [key]: event.target.checked })} />
  </label>;
  return <section className="skills-settings" aria-label="Skills settings">
    {toggle("Bots may propose skills", "A proposed skill or skill change waits until you review it.", "proposalsAllowed")}
    {toggle("Learn skills automatically", "After enough tool steps, a short background review may draft a skill for you to review. Uses your credits.", "learnAutomatically", data?.proposalsAllowed === false)}
    <label className="skills-setting">
      <span><strong>Steps before a review</strong><span>Tool steps in a conversation before it is reviewed, 3 to 100.</span></span>
      <input type="number" min={3} max={100} className="skills-number" aria-label="Steps before a review" disabled={!data?.learnAutomatically}
        value={steps ?? String(data?.reviewSteps ?? 10)} onChange={(event) => setSteps(event.target.value)}
        onKeyDown={(event) => { if (event.key === "Enter") event.currentTarget.blur(); }}
        onBlur={() => { if (steps !== null) { save({ reviewSteps: Number(steps) }); setSteps(null); } }} />
    </label>
    <ShareLearnedSetting value={data?.shareLearned ?? "off"} disabled={!data || data.proposalsAllowed === false} save={(shareLearned) => save({ shareLearned })} />
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}

sidebarSections.register({ id: "skills", order: 60, render: () => <Section title="Skills">
  <button type="button" className="crew-row skills-nav" onClick={() => openFinder()}><span className="crew-row-copy"><strong>Skill Finder</strong><span>Library, bots and this computer</span></span></button>
</Section> });
profileTabs.register({ id: "skills", label: "Skills", appliesTo: ["bot", "channel"], render: ({ chat, bot, channel }) =>
  <SkillsTab key={`${chat.kind}:${chat.id}`} chat={chat} name={bot?.name ?? channel?.name ?? "This bot"} /> });
messageRenderers.register(toolRenderer({ id: "skills-propose", tool: "skill_propose", render: ({ tool }) => <ProposalCard tool={tool} /> }));
messageRenderers.register(toolRenderer({ id: "skills-manage", tool: "skill_manage", render: ({ tool }) => <ProposalCard tool={tool} /> }));
chatMenuItems.register({ id: "skills-save", label: "Save as skill", appliesTo: ["bot", "channel"], run: async (record, view) => {
  const chat = { kind: "leadId" in record ? "channel" as const : "bot" as const, id: record.id };
  view.select(chat);
  setTimeout(() => openProfileTab("skills"), 50);
  const result = await skillsApi.learnNow(chat);
  if (!result.proposalId) view.report(result.notice);
} });
settingsSections.register({ id: "skills", label: "Skill learning", render: () => <SkillsSettings /> });
overlays.register({ id: "skill-finder", render: () => <SkillFinder /> });
paletteCommands.register({ id: "skills", order: 20, label: () => t("palette.skills"), keywords: () => [t("palette.skillsKeyword")], run: () => openFinder() });
