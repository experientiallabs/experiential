import { Plus } from "lucide-react";
import type { CrewBot, CrewChat, CrewRoster } from "../../shared.js";
import { BotAvatar, TeamAvatar } from "./Avatar.js";
import { useModelName } from "../components/ModelPicker.js";

export function chatConversation(roster: CrewRoster, chat: CrewChat | null): string | null {
  if (!chat) return null;
  const owner = chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.teams.find((team) => team.id === chat.id);
  return owner?.conversationId ?? null;
}

function Section({ title, add, addLabel, children }: { title: string; add: () => void; addLabel: string; children: React.ReactNode }) {
  return <section className="crew-section" aria-label={title}>
    <div className="sidebar-group-heading"><h2 className="pl-2">{title}</h2><button className="icon-button" aria-label={addLabel} title={addLabel} onClick={add}><Plus size={15} /></button></div>
    <div className="flex flex-col gap-0.5">{children}</div>
  </section>;
}

export function CrewSidebar({ roster, selected, runningConversation, unread, select, newBot, newTeam }: {
  roster: CrewRoster; selected: CrewChat | null; runningConversation: string | null; unread: ReadonlySet<string>;
  select: (chat: CrewChat) => void; newBot: () => void; newTeam: () => void;
}) {
  const modelName = useModelName();
  const name = (id: string) => roster.bots.find((bot) => bot.id === id)?.name ?? "";
  const isSelected = (kind: CrewChat["kind"], id: string) => selected?.kind === kind && selected.id === id;
  const row = (kind: CrewChat["kind"], id: string, conversationId: string, title: string, subtitle: string, avatar: (working: boolean) => React.ReactNode) => {
    const working = runningConversation === conversationId;
    return <button key={id} className="crew-row" aria-current={isSelected(kind, id) ? "page" : undefined} onClick={() => select({ kind, id })}
      aria-label={`${title}${working ? ", working" : unread.has(conversationId) ? ", new reply" : ""}`}>
      {avatar(working)}
      <span className="crew-row-copy"><strong>{title}</strong><span>{working ? "Working..." : subtitle}</span></span>
      {unread.has(conversationId) && !isSelected(kind, id) && <span className="crew-unread" aria-hidden="true" />}
    </button>;
  };
  const botRow = (bot: CrewBot) => row("bot", bot.id, bot.conversationId, bot.name, bot.role || modelName(bot.model), (working) => <BotAvatar bot={bot} size={30} state={working ? "working" : undefined} />);
  return <nav className="sidebar-navigation min-h-0 overflow-y-auto" aria-label="Crew">
    <Section title="Bots" add={newBot} addLabel="New bot">
      {roster.bots.length ? roster.bots.map(botRow) : <p className="px-2 py-1 text-xs text-muted">No bots yet.</p>}
    </Section>
    <Section title="Teams" add={newTeam} addLabel="New team">
      {roster.teams.length ? roster.teams.map((team) => row("team", team.id, team.conversationId, team.name,
        [name(team.leadId), ...team.memberIds.map(name)].filter(Boolean).join(", "), (working) => <TeamAvatar size={30} state={working ? "working" : undefined} />))
        : <p className="px-2 py-1 text-xs leading-5 text-muted">A team chat has a lead bot that hands work to the others.</p>}
    </Section>
  </nav>;
}
