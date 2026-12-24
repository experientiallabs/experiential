/**
 * Cloud bots in Crew (host: main/crew-features/cloud.ts). A bot whose `extensions.cloud` names a
 * cloud agent stays in the roster with its face, carries a cloud mark and its machine's state on its
 * row, and opens the shared cloud chat (crew/cloud) instead of a local one. "New cloud bot" (the "+"
 * menu, ⌘K, the start screen) and "Move to cloud" (a bot's menu) make one. Everything shows only with
 * early access (`capabilities.enabled`).
 */
import { useEffect, useSyncExternalStore } from "react";
import { Cloud } from "lucide-react";
import { CLOUD_FEATURE_ID, type CloudAgent, type CloudBotLink } from "../../../../cloud-types.js";
import { crewColors, type CrewBot } from "../../../../shared.js";
import { CloudChat } from "../../cloud/CloudChat.js";
import { CreateCloudDialog, type CloudDraft } from "../../cloud/CreateCloud.js";
import { cloudState, cloudStateWord } from "../../cloud/model.js";
import { cloudEnabled, useCloudBoot, useCloudStore } from "../../cloud/store.js";
import { t } from "../../locales/use-locale.js";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { mainViews } from "../../slots/main-views.js";
import { overlays } from "../../slots/overlays.js";
import { paletteCommands } from "../../slots/palette.js";
import { rowMarks } from "../../slots/sidebar.js";
import type { CrewView } from "../../slots/types.js";
import { newItems } from "../../slots/workspace.js";
import { crewFeature, extensionOf, useCrewView } from "../../view.js";
import type { CloudFeatureApi } from "../../../../main/crew-features/cloud.js";

const api = crewFeature<CloudFeatureApi>(CLOUD_FEATURE_ID);

export function cloudLinkOf(bot: CrewBot | undefined): CloudBotLink | null {
  const link = extensionOf<Partial<CloudBotLink>>(bot, CLOUD_FEATURE_ID);
  return link && typeof link.agentId === "string" && link.agentId ? { agentId: link.agentId } : null;
}

/** Which create dialog is open: a new cloud bot, or a bot moving to the cloud. */
type Creating = { kind: "new" } | { kind: "move"; bot: CrewBot; draft: CloudDraft } | null;
let creating: Creating = null;
const listeners = new Set<() => void>();
const setCreating = (next: Creating) => { creating = next; for (const listener of listeners) listener(); };
const useCreating = () => useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => creating);

/** Move to cloud: the bot's name, model, persona and memory, and its recent conversation as the first message. */
async function moveToCloud(bot: CrewBot, view: CrewView): Promise<void> {
  try {
    const carried = await api.carry(bot.id);
    const persona = [bot.role.trim(), bot.personality.trim()].filter(Boolean).join("\n\n");
    setCreating({ kind: "move", bot, draft: {
      name: bot.name, model: bot.model, instructions: persona, memory: carried.memory,
      ...carried.context ? { firstMessage: `${t("cloud.create.context", { name: bot.name })}\n\n${carried.context}` } : {},
    } });
  } catch (error) { view.report((error as Error).message); }
}

/** A new bot in the roster for a cloud agent just made, linked to it. */
async function addCloudBot(agent: CloudAgent, view: CrewView): Promise<CrewBot> {
  const used = new Set(view.roster.bots.map((bot) => bot.color));
  const color = crewColors.find((entry) => !used.has(entry)) ?? crewColors[view.roster.bots.length % crewColors.length]!;
  const bot = await window.desktop.crew.saveBot(null, { name: agent.name, role: "", personality: agent.instructions ?? "", model: agent.model, color });
  await api.link(bot.id, agent.agentId);
  return bot;
}

function CloudOverlay({ view }: { view: CrewView }) {
  useCloudBoot(true);
  const open = useCreating();
  const store = useCloudStore();
  const requests = store.createRequests;
  // The start screen's "Make a cloud agent".
  useEffect(() => { if (requests > 0) setCreating({ kind: "new" }); }, [requests]);
  if (!open || store.capabilities?.enabled !== true) return null;
  const close = () => setCreating(null);
  if (open.kind === "new") return <CreateCloudDialog title={t("cloud.create.botTitle")} close={close} created={async (agent) => {
    close();
    try { const bot = await addCloudBot(agent, view); await view.refresh(); view.select({ kind: "bot", id: bot.id }); }
    catch (error) { view.report((error as Error).message); }
  }} />;
  const bot = open.bot;
  return <CreateCloudDialog title={t("cloud.create.moveTitle", { name: bot.name })} action={t("cloud.create.moveAction")} draft={open.draft} close={close} created={async (agent) => {
    close();
    try { await api.link(bot.id, agent.agentId); await view.refresh(); view.select({ kind: "bot", id: bot.id }); }
    catch (error) { view.report((error as Error).message); }
  }} />;
}

function CrewCloudChat({ view, agentId }: { view: CrewView; agentId: string }) {
  const bot = view.bot!;
  return <CloudChat key={agentId} agentId={agentId} menuOptions={{
    renamed: (name) => void window.desktop.crew.patchBot(bot.id, { name }).then(() => view.refresh()),
    // Deleting is the roster's own removal (with its undo); the agent goes when the removal is final.
    remove: async () => { await window.desktop.crew.removeBot(bot.id); await view.refresh(); },
  }} />;
}

mainViews.register({ id: "cloud-bot", order: 10,
  applies: (view) => cloudEnabled() && !!cloudLinkOf(view.bot) && view.selected?.kind === "bot",
  render: (view) => <CrewCloudChat view={view} agentId={cloudLinkOf(view.bot)!.agentId} /> });

rowMarks.register({ id: "cloud", useMark: (chat) => {
  const view = useCrewView();
  const store = useCloudStore();
  if (store.capabilities?.enabled !== true || !chat.id) return null;
  const link = cloudLinkOf(view.roster.bots.find((bot) => bot.id === chat.id));
  if (!link) return null;
  const agent = store.agents.find((entry) => entry.agentId === link.agentId);
  const state = agent ? cloudState(agent) : null;
  const label = state ? t("cloud.mark.label", { state: cloudStateWord(state) }) : t("cloud.sidebar.heading");
  return { label, node: <span className="cloud-mark" data-cloud-state={state ?? undefined}>
    <Cloud size={12} aria-hidden="true" />{state && state !== "sleeping" && <span className="cloud-mark-word" aria-hidden="true">{cloudStateWord(state)}</span>}
  </span> };
} });

chatMenuItems.register({ id: "cloud-move", order: 45, appliesTo: ["bot"], get label() { return t("cloud.menu.moveToCloud"); },
  hidden: (record) => !cloudEnabled() || !!cloudLinkOf(record as CrewBot),
  run: (record, view) => moveToCloud(record as CrewBot, view) });

newItems.register({ id: "cloud-bot", order: 30, label: () => t("cloud.menu.newBot"), hidden: () => !cloudEnabled(), run: () => setCreating({ kind: "new" }) });

paletteCommands.register({ id: "cloud-new-bot", order: 70, label: () => t("cloud.palette.new"), keywords: () => t("cloud.palette.keywords").split(" "),
  hidden: () => !cloudEnabled(), run: () => setCreating({ kind: "new" }) });

overlays.register({ id: "cloud", order: 40, render: (view) => <CloudOverlay view={view} /> });
