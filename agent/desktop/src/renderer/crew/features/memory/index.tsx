import { useCallback, useEffect, useState } from "react";
import { TriangleAlert } from "lucide-react";
import { headerActions } from "../../slots/header.js";
import { messageFooters, messageRenderers, toolRenderer } from "../../slots/messages.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import type { CrewView } from "../../slots/types.js";
import { memoryApi, openConversationNotes, openMemoryTab, useMemoryChanged } from "./api.js";
import { activityCards } from "../../slots/activity-cards.js";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { discoveryNow, exposed, useExposed } from "../../discovery/store.js";
import type { CrewBot } from "../../../../shared.js";
import type { MemoryOverview } from "../../../../main/crew-features/memory.js";
import { AboutYou } from "./AboutYou.js";
import { BotMemoryTab } from "./BotMemoryTab.js";
import { MemoryCard, ProposalCard } from "./MemoryCard.js";
import { PrivateChatDisclosure } from "./Disclosure.js";
import { MemorySettings } from "./MemoryUpkeep.js";
import { TeamMemoryTab } from "./TeamMemoryTab.js";
import { t as translate, useT } from "../../locales/use-locale.js";
import { IconButton } from "../../../ui/index.js";

/** The header's mark when part of the open bot's MEMORY.md no longer loads. */
function LimitMark({ botId, name }: { botId: string; name: string }) {
  const t = useT();
  const [cut, setCut] = useState(0);
  const load = useCallback(() => void memoryApi.limit(botId).then((limit) => setCut(limit?.cutLines ?? 0), () => setCut(0)), [botId]);
  useMemoryChanged({ kind: "bot", id: botId }, load);
  if (!cut) return null;
  const text = t("knowledge.memory.limit", { count: cut, name });
  return <IconButton className="memory-limit" label={text} icon={<TriangleAlert size={15} />} onClick={() => openMemoryTab("memory")} />;
}

/** The Activity tab's row for what the bot remembers: Off, Nothing yet, or how many notes; it opens Memory. */
function RemembersCard({ bot }: { bot: CrewBot }) {
  const t = useT();
  const shown = useExposed("memory");
  const [data, setData] = useState<MemoryOverview | null>(null);
  const load = useCallback(() => void memoryApi.overview(bot.id).then(setData, () => setData(null)), [bot.id]);
  useMemoryChanged({ kind: "bot", id: bot.id }, load);
  if (!shown || !data) return null;
  const meta = !data.enabled ? t("knowledge.memory.rememberOff") : data.entries.length ? t("knowledge.memory.noteCount", { count: data.entries.length }) : t("knowledge.memory.nothingYet");
  return <section aria-label={t("knowledge.memory.tab")}>
    <h3>{t("knowledge.memory.tab")}</h3>
    <ul className="crew-bp-list"><li>
      <button type="button" className="crew-bp-row" onClick={() => openMemoryTab("memory")}>
        <span className="crew-bp-row-title">{t("knowledge.memory.whatItRemembers")}</span>
        <span className="crew-bp-row-meta">{meta}</span>
      </button>
    </li></ul>
  </section>;
}

// Slot labels are read at render, so a getter follows the window's language.
profileTabs.register({ id: "memory", get label() { return translate("knowledge.memory.tab"); }, order: 24, appliesTo: ["bot"], place: "settings", render: ({ bot }) => (bot ? <BotMemoryTab key={bot.id} bot={bot} /> : null) });
profileTabs.register({ id: "team-memory", get label() { return translate("knowledge.memory.tab"); }, order: 20, appliesTo: ["channel"], place: "settings", render: ({ channel }) => (channel ? <TeamMemoryTab key={channel.id} channel={channel} /> : null) });
messageRenderers.register(toolRenderer({ id: "memory-update", tool: "memory_update", render: ({ tool, running }) => <MemoryCard tool={tool} running={running} /> }));
messageRenderers.register(toolRenderer({ id: "memory-proposal", tool: "propose_team_memory", render: ({ tool, running }) => <ProposalCard tool={tool} running={running} /> }));
// A channel reply that drew on the bot's private chat with the person says so.
messageFooters.register({ id: "memory-private-chat", order: 10, render: ({ turn, running, view }) => (view.selected?.kind === "channel" ? <PrivateChatDisclosure turn={turn} running={running} /> : null) });
headerActions.register({ id: "memory-limit", order: 20, render: (view: CrewView) => (view.bot ? <LimitMark key={view.bot.id} botId={view.bot.id} name={view.bot.name} /> : null) });
activityCards.register({ id: "memory", order: 25, render: ({ bot }) => <RemembersCard key={bot.id} bot={bot} /> });
// A chat's own memory from the chat: a bot opens on this conversation's notes, a channel on its team memory.
chatMenuItems.register({ id: "memory", order: 45, appliesTo: ["bot", "channel"], get label() { return translate("knowledge.memory.tab"); }, hidden: () => !exposed(discoveryNow(), "memory"),
  run: (record, view) => {
    if ("leadId" in record) { view.select({ kind: "channel", id: record.id }); openMemoryTab("team-memory"); return; }
    const here = view.selected?.kind === "bot" && view.selected.id === record.id && view.conversationId ? view.conversationId : record.conversationId;
    view.select({ kind: "bot", id: record.id });
    openConversationNotes(record.id, here);
  } });
settingsSections.register({ id: "about-you", get label() { return translate("knowledge.memory.about"); }, order: 20, render: () => <AboutYou /> });
settingsSections.register({ id: "memory", get label() { return translate("knowledge.memory.tab"); }, order: 21, render: (view) => <MemorySettings view={view} /> });

/** Keeps each bot's instruction history: the host snapshots any bot whose instructions changed. */
function InstructionWatcher({ roster }: { roster: CrewView["roster"] }) {
  const key = roster.bots.map((bot) => `${bot.id}:${bot.name}:${bot.role}:${bot.model}:${bot.personality}`).join("|");
  useEffect(() => { void memoryApi.snapshot().catch(() => {}); }, [key]);
  return null;
}
headerActions.register({ id: "memory-history", order: 21, render: (view: CrewView) => <InstructionWatcher roster={view.roster} /> });
