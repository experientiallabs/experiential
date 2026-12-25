/**
 * The classic app's cloud sessions: a "Cloud" group in the sidebar under Chats (only with early
 * access), each session a row with the cloud mark and its machine's state, and "New cloud session".
 */
import { useEffect, useState, type ReactNode } from "react";
import { ChevronDown, ChevronRight, MoreHorizontal, Plus } from "lucide-react";
import type { CloudAgent } from "../../../cloud-types.js";
import { Menu, useMenu } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { CloudMark, ProblemLine } from "./parts.js";
import { useCloudMenu } from "./menu.js";
import { cloudState, cloudStateWord } from "./model.js";
import { blockedReason, CloudError, loadCloud, useCloudBoot, useCloudStore } from "./store.js";
import { CreateCloudDialog } from "./CreateCloud.js";
import { CloudChat } from "./CloudChat.js";
import { useFilesRequest } from "./files.js";

function CloudRow({ agent, selected, select, deleted }: { agent: CloudAgent; selected: boolean; select(): void; deleted(agentId: string): void }) {
  const t = useT();
  const anchor = useMenu();
  const [problem, setProblem] = useState<CloudError | null>(null);
  const menu = useCloudMenu(agent, { failed: setProblem, deleted });
  const state = cloudState(agent);
  return <li className={`thread-row ${selected ? "current" : ""}`} data-cloud-row={agent.agentId}
    onContextMenu={(event) => { event.preventDefault(); anchor.open({ x: event.clientX, y: event.clientY }); }}>
    <button type="button" className="project-thread cloud-row" aria-current={selected ? "page" : undefined} title={agent.name} onClick={select}
      aria-label={t("cloud.sidebar.row", { name: agent.name, state: cloudStateWord(state) })}>
      <CloudMark agent={agent} />
      <span className="min-w-0 flex-1 truncate">{agent.name}</span>
      <span className="cloud-row-state" aria-hidden="true">{cloudStateWord(state)}</span>
    </button>
    <button type="button" className="thread-more icon-button" aria-label={t("cloud.menu.label", { name: agent.name })} aria-haspopup="menu"
      onClick={(event) => anchor.toggle(event.currentTarget)}><MoreHorizontal size={14} /></button>
    {anchor.anchor && <Menu entries={menu.entries} anchor={anchor.anchor} label={t("cloud.menu.label", { name: agent.name })} close={anchor.close} align="end" />}
    {problem && <div className="px-2 pt-1"><ProblemLine error={problem} dismiss={() => setProblem(null)} /></div>}
    {menu.dialogs}
  </li>;
}

export function CloudSidebarGroup({ selectedId, select, create, deleted }: {
  selectedId: string | null; select(agentId: string): void; create(): void; deleted(agentId: string): void;
}) {
  const t = useT();
  const store = useCloudStore();
  const [expanded, setExpanded] = useState(true);
  if (store.capabilities?.enabled !== true) return null;
  const Chevron = expanded ? ChevronDown : ChevronRight;
  return <section className="sidebar-group" aria-labelledby="cloud-heading" data-testid="cloud-sidebar">
      <div className="sidebar-group-heading">
        <h2 id="cloud-heading" className="min-w-0 flex-1">
          <button type="button" aria-expanded={expanded} aria-controls="cloud-list" className="flex min-h-8 w-full items-center gap-1.5 rounded-control text-start hover:text-ink"
            onClick={() => setExpanded(!expanded)}><Chevron size={13} aria-hidden="true" />{t("cloud.sidebar.heading")}</button>
        </h2>
        {(store.capabilities.canCreate || store.capabilities.verificationRequired) && <button type="button" className="icon-button" aria-label={t("cloud.sidebar.new")} title={t("cloud.sidebar.new")} onClick={create}><Plus size={16} /></button>}
      </div>
      <div id="cloud-list" className="sidebar-group-list" hidden={!expanded}>
        {/* Why this key cannot make one, with its fix (sign in again for a key that acts for no member). */}
        {blockedReason(store.capabilities) && <div className="px-2 pb-1">
          <ProblemLine error={new CloudError({ code: blockedReason(store.capabilities)!, status: 403, message: "" })} retry={() => void loadCloud(true)} /></div>}
        {store.agents.length > 0 && <ul aria-label={t("cloud.sidebar.heading")}>
          {store.agents.map((agent) => <CloudRow key={agent.agentId} agent={agent} selected={agent.agentId === selectedId} select={() => select(agent.agentId)} deleted={deleted} />)}
        </ul>}
      </div>
  </section>;
}

/**
 * The classic window's cloud state in one hook: which session is open (beside the local selection,
 * which it replaces while open), the sidebar group, the chat, and the create dialog.
 */
export function useClassicCloud(connected: boolean): {
  openId: string | null; title: string | null; close(): void; sidebar: ReactNode; chat: ReactNode; dialog: ReactNode;
} {
  const store = useCloudStore();
  useCloudBoot(connected);
  const [openId, setOpenId] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  // Files… from a row whose chat is not open opens that chat; it then shows the Files sheet.
  const files = useFilesRequest();
  useEffect(() => { if (files && store.agents.some((agent) => agent.agentId === files.agentId)) setOpenId(files.agentId); }, [files?.at]);
  const requests = store.createRequests;
  useEffect(() => { if (requests > 0) setCreating(true); }, [requests]);
  const open = openId && store.agents.some((agent) => agent.agentId === openId) ? openId : null;
  const enabled = store.capabilities?.enabled === true;
  return {
    openId: enabled ? open : null,
    title: store.agents.find((agent) => agent.agentId === open)?.name ?? null,
    close: () => setOpenId(null),
    sidebar: <CloudSidebarGroup selectedId={open} select={setOpenId} create={() => setCreating(true)} deleted={(id) => setOpenId((current) => current === id ? null : current)} />,
    chat: enabled && open ? <CloudChat key={open} agentId={open} menuOptions={{ deleted: () => setOpenId(null) }} /> : null,
    dialog: creating && enabled ? <CreateCloudDialog close={() => setCreating(false)} created={(agent) => { setCreating(false); setOpenId(agent.agentId); }} /> : null,
  };
}
