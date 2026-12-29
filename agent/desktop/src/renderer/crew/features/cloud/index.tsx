/**
 * Cloud bots in Crew (host: main/crew-features/cloud.ts). A bot whose `extensions.cloud` names a
 * cloud agent stays in the roster with its face, carries a cloud mark and its machine's state on its
 * row, and opens the shared cloud chat (crew/cloud) instead of a local one. "New cloud bot" (the "+"
 * menu, ⌘K, the start screen) and "Move to cloud" (a bot's menu) make one. Everything shows only with
 * early access (`capabilities.enabled`).
 */
import { useEffect, useState, useSyncExternalStore } from "react";
import { Cloud, CloudOff } from "lucide-react";
import { CLOUD_FEATURE_ID, type CloudAgent, type CloudBotLink } from "../../../../cloud-types.js";
import { crewColors, type CrewBot } from "../../../../shared.js";
import { CloudChat } from "../../cloud/CloudChat.js";
import { CreateCloudDialog, type CloudDraft } from "../../cloud/CreateCloud.js";
import { cloudProblem, cloudState, cloudStateWord } from "../../cloud/model.js";
import { blockedReason, cloudCall, cloudCanCreate, cloudEnabled, CloudError, loadCloud, useCloudBoot, useCloudStore } from "../../cloud/store.js";
import { CloudMark, ProblemLine } from "../../cloud/parts.js";
import { CloudHeader, CloudPanel } from "./panel.js";
import { Section } from "../../sidebar/Section.js";
import { Button } from "../../../ui/index.js";
import { sidebarSections } from "../../slots/sidebar.js";
import { t, useT } from "../../locales/use-locale.js";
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

/** Deleting is the roster's own removal (with its undo); the agent goes when the removal is final. */
function menuOptionsFor(bot: CrewBot, view: CrewView) {
  return {
    renamed: (name: string) => void window.desktop.crew.patchBot(bot.id, { name }).then(() => view.refresh()),
    remove: async () => { await window.desktop.crew.removeBot(bot.id); await view.refresh(); },
  };
}

function CrewCloudChat({ view, agentId }: { view: CrewView; agentId: string }) {
  const t = useT();
  const store = useCloudStore();
  const bot = view.bot!;
  // The agent was deleted elsewhere (another device, the classic app): say so, and offer the bot back as a local one.
  if (store.listed && !store.agents.some((agent) => agent.agentId === agentId)) return <div className="cloud-chat" data-testid="cloud-gone">
    <div className="m-auto flex max-w-[420px] flex-col items-center gap-3 text-center">
      <p className="text-body text-muted">{t("cloud.problem.gone")}</p>
      <div className="flex gap-2">
        <Button onClick={() => void api.link(bot.id, null).then(() => view.refresh()).catch((error: Error) => view.report(error.message))}>{t("cloud.crew.makeLocal")}</Button>
        <Button variant="ghost" onClick={() => void window.desktop.crew.removeBot(bot.id).then(() => view.refresh()).catch((error: Error) => view.report(error.message))}>{t("cloud.crew.removeBot")}</Button>
      </div>
    </div>
  </div>;
  // The header and the panel carry the state, schedule and menu: no bar of its own here.
  return <CloudChat key={agentId} agentId={agentId} menuOptions={menuOptionsFor(bot, view)} bar={false} />;
}

/** Cloud agents no bot stands for (made in the classic app or on another device), each a click from the roster. */
function UnlinkedCloud({ view }: { view: CrewView }) {
  const t = useT();
  const store = useCloudStore();
  const [adding, setAdding] = useState<string | null>(null);
  if (store.capabilities?.enabled !== true) return null;
  const linked = new Set(view.roster.bots.flatMap((bot) => { const link = cloudLinkOf(bot); return link ? [link.agentId] : []; }));
  const loose = store.agents.filter((agent) => !linked.has(agent.agentId));
  const blocked = blockedReason(store.capabilities);
  if (!loose.length && !blocked) return null;
  async function add(agent: CloudAgent) {
    setAdding(agent.agentId);
    // The list carries no instructions (only hasInstructions): read the agent itself for the bot's persona.
    try { const full = await cloudCall(window.desktop.cloud.get(agent.agentId)); const bot = await addCloudBot(full, view); await view.refresh(); view.select({ kind: "bot", id: bot.id }); }
    catch (error) { view.report(error instanceof CloudError ? cloudProblem(error.failure).text : (error as Error).message); }
    finally { setAdding(null); }
  }
  return <Section title={t("cloud.sidebar.heading")}>
    {blocked && <div className="px-2 pb-1"><ProblemLine error={new CloudError({ code: blocked, status: 403, message: "" })} retry={() => void loadCloud(true)} /></div>}
    {loose.map((agent) => <div key={agent.agentId} className="cloud-loose-row" data-cloud-loose={agent.agentId}>
      <CloudMark agent={agent} />
      <span className="min-w-0 flex-1 truncate text-[13px]" title={agent.name}>{agent.name}</span>
      <Button size="sm" variant="ghost" disabled={adding === agent.agentId} aria-label={t("cloud.crew.addNamed", { name: agent.name })} onClick={() => void add(agent)}>{t("cloud.panel.add")}</Button>
    </div>)}
  </Section>;
}

/** A hook: the cloud agent the open bot stands for. */
function useLinkedAgent(view: CrewView): CloudAgent | undefined {
  const store = useCloudStore();
  const link = cloudLinkOf(view.bot);
  return link ? store.agents.find((agent) => agent.agentId === link.agentId) : undefined;
}
function HeaderFor({ view }: { view: CrewView }) { return <CloudHeader bot={view.bot!} agent={useLinkedAgent(view)} />; }
function PanelFor({ view }: { view: CrewView }) {
  const agent = useLinkedAgent(view);
  return agent ? <CloudPanel key={agent.agentId} bot={view.bot!} agent={agent} menuOptions={menuOptionsFor(view.bot!, view)} /> : null;
}

mainViews.register({ id: "cloud-bot", order: 10,
  applies: (view) => cloudEnabled() && !!cloudLinkOf(view.bot) && view.selected?.kind === "bot",
  render: (view) => <CrewCloudChat view={view} agentId={cloudLinkOf(view.bot)!.agentId} />,
  header: (view) => <HeaderFor view={view} />,
  panel: (view) => <PanelFor view={view} /> });

sidebarSections.register({ id: "cloud-unlinked", order: 20, render: (view) => <UnlinkedCloud key="cloud-unlinked" view={view} /> });

rowMarks.register({ id: "cloud", useMark: (chat) => {
  const view = useCrewView();
  const store = useCloudStore();
  if (store.capabilities?.enabled !== true || !chat.id) return null;
  const link = cloudLinkOf(view.roster.bots.find((bot) => bot.id === chat.id));
  if (!link) return null;
  const agent = store.agents.find((entry) => entry.agentId === link.agentId);
  // Deleted elsewhere (another device, the classic app): the row says so until the bot is made local or removed.
  if (!agent && store.listed) return { label: t("cloud.mark.gone"), node: <span className="cloud-mark" data-cloud-state="gone"><CloudOff size={12} aria-hidden="true" /></span> };
  const state = agent ? cloudState(agent) : null;
  const label = state ? t("cloud.mark.label", { state: cloudStateWord(state) }) : t("cloud.sidebar.heading");
  return { label, node: <span className="cloud-mark" data-cloud-state={state ?? undefined}>
    <Cloud size={12} aria-hidden="true" />{state && state !== "sleeping" && <span className="cloud-mark-word" aria-hidden="true">{cloudStateWord(state)}</span>}
  </span> };
} });

chatMenuItems.register({ id: "cloud-move", order: 45, appliesTo: ["bot"], get label() { return t("cloud.menu.moveToCloud"); },
  hidden: (record) => !cloudCanCreate() || !!cloudLinkOf(record as CrewBot),
  run: (record, view) => {
    const bot = record as CrewBot;
    // A cloud bot cannot be in a channel (it would run here in the channel's rounds): say so before moving.
    if (view.roster.channels.some((channel) => channel.leadId === bot.id || channel.memberIds.includes(bot.id))) { view.report(t("cloud.crew.inChannel", { name: bot.name })); return; }
    return moveToCloud(bot, view);
  } });

newItems.register({ id: "cloud-bot", order: 30, label: () => t("cloud.menu.newBot"), hidden: () => !cloudCanCreate(), run: () => setCreating({ kind: "new" }) });

paletteCommands.register({ id: "cloud-new-bot", order: 70, label: () => t("cloud.palette.new"), keywords: () => t("cloud.palette.keywords").split(" "),
  hidden: () => !cloudCanCreate(), run: () => setCreating({ kind: "new" }) });

overlays.register({ id: "cloud", order: 40, render: (view) => <CloudOverlay view={view} /> });
