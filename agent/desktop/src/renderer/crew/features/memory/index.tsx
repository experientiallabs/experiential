import { useCallback, useEffect, useState } from "react";
import { TriangleAlert } from "lucide-react";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { headerActions } from "../../slots/header.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import type { CrewView } from "../../slots/types.js";
import { memoryApi, openMemoryTab, useMemoryChanged } from "./api.js";
import { AboutYou } from "./AboutYou.js";
import { BotMemoryTab } from "./BotMemoryTab.js";
import { MemoryCard, ProposalCard } from "./MemoryCard.js";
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

// Slot labels are read at render, so a getter follows the window's language.
profileTabs.register({ id: "memory", get label() { return translate("knowledge.memory.tab"); }, order: 20, appliesTo: ["bot"], place: "settings", render: ({ bot }) => (bot ? <BotMemoryTab key={bot.id} bot={bot} /> : null) });
profileTabs.register({ id: "team-memory", get label() { return translate("knowledge.memory.tab"); }, order: 20, appliesTo: ["channel"], place: "settings", render: ({ channel }) => (channel ? <TeamMemoryTab key={channel.id} channel={channel} /> : null) });
messageRenderers.register(toolRenderer({ id: "memory-update", tool: "memory_update", render: ({ tool, running }) => <MemoryCard tool={tool} running={running} /> }));
messageRenderers.register(toolRenderer({ id: "memory-proposal", tool: "propose_team_memory", render: ({ tool, running }) => <ProposalCard tool={tool} running={running} /> }));
headerActions.register({ id: "memory-limit", order: 20, render: (view: CrewView) => (view.bot ? <LimitMark key={view.bot.id} botId={view.bot.id} name={view.bot.name} /> : null) });
settingsSections.register({ id: "about-you", get label() { return translate("knowledge.memory.about"); }, order: 20, render: () => <AboutYou /> });
settingsSections.register({ id: "memory", get label() { return translate("knowledge.memory.tab"); }, order: 21, render: (view) => <MemorySettings view={view} /> });

/** Keeps each bot's instruction history: the host snapshots any bot whose instructions changed. */
function InstructionWatcher({ roster }: { roster: CrewView["roster"] }) {
  const key = roster.bots.map((bot) => `${bot.id}:${bot.name}:${bot.role}:${bot.model}:${bot.personality}`).join("|");
  useEffect(() => { void memoryApi.snapshot().catch(() => {}); }, [key]);
  return null;
}
headerActions.register({ id: "memory-history", order: 21, render: (view: CrewView) => <InstructionWatcher roster={view.roster} /> });
chatMenuItems.register({
  id: "memory", get label() { return translate("knowledge.memory.tab"); }, order: 20, appliesTo: ["bot", "channel"],
  run: (record, view) => {
    const channel = "leadId" in record;
    view.select({ kind: channel ? "channel" : "bot", id: record.id });
    openMemoryTab(channel ? "team-memory" : "memory");
  },
});
