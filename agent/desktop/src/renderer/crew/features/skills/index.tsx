import { useState } from "react";
import { Section } from "../../CrewSidebar.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { sidebarSections } from "../../slots/sidebar.js";
import { openFinder, problemText, skillsApi, useSkillsData } from "./api.js";
import { SkillFinder } from "./Finder.js";
import { ProposalCard } from "./ProposalCard.js";
import { SkillsTab } from "./SkillsTab.js";

function SkillsSettings() {
  const { data, reload } = useSkillsData(() => skillsApi.settings(), []);
  const [problem, setProblem] = useState<string | null>(null);
  return <section className="skills-settings" aria-label="Skills settings">
    <label className="skills-setting">
      <span><strong>Bots may propose skills</strong><span>A proposed skill stays off until you review and enable it.</span></span>
      <input type="checkbox" role="switch" className="skills-switch" checked={data?.proposalsAllowed ?? true} disabled={!data}
        onChange={(event) => void skillsApi.setSettings({ proposalsAllowed: event.target.checked }).then(reload, (error) => setProblem(problemText(error)))} />
    </label>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}

sidebarSections.register({ id: "skills", order: 60, render: () => <Section title="Skills">
  <button type="button" className="crew-row skills-nav" onClick={() => openFinder()}><span className="crew-row-copy"><strong>Skill Finder</strong><span>Library, bots and this computer</span></span></button>
</Section> });
profileTabs.register({ id: "skills", label: "Skills", appliesTo: ["bot", "channel"], render: ({ chat, bot, channel }) =>
  <SkillsTab key={`${chat.kind}:${chat.id}`} chat={chat} name={bot?.name ?? channel?.name ?? "This bot"} /> });
messageRenderers.register(toolRenderer({ id: "skills-propose", tool: "skill_propose", render: ({ tool }) => <ProposalCard tool={tool} /> }));
settingsSections.register({ id: "skills", label: "Skills", render: () => <SkillsSettings /> });
overlays.register({ id: "skill-finder", render: () => <SkillFinder /> });
