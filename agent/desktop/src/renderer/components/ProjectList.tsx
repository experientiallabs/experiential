import { type ReactNode, useState, type DragEvent } from "react";
import { Archive, ChevronDown, ChevronRight, Folder, FolderOpen, GitFork, MoreHorizontal, Plus, RefreshCw, SquarePen, Trash2 } from "lucide-react";
import type { ChatDraft, ConnectorStatus, Conversation, DropEdge } from "../../shared.js";
import { sidebarOrder } from "../../conversation-order.js";
import { useT } from "../crew/locales/use-locale.js";

export function folderName(path: string): string {
  return path.split("/").filter(Boolean).at(-1) ?? path;
}

interface Props {
  projects: string[];
  conversations: Conversation[];
  connectors: ConnectorStatus[];
  selectedId: string | null;
  draft: ChatDraft | null;
  runningId?: string;
  onOpen: () => Promise<string | null>;
  onCreate: (project?: string) => void;
  onFocusDraft: () => void;
  onSelect: (conversation: Conversation) => void;
  onAction: (thread: Conversation, action: "fork" | "refresh-connectors" | "archive" | "restore" | "delete") => Promise<void>;
  onMove: (id: string, targetId: string, edge: DropEdge) => Promise<void>;
}

type SidebarSection = "projects" | "chats";

function SectionToggle({ section, expanded, onToggle, children }: {
  section: SidebarSection;
  expanded: boolean;
  onToggle: (section: SidebarSection) => void;
  children: string;
}) {
  const Chevron = expanded ? ChevronDown : ChevronRight;
  return <h2 id={`${section}-heading`} className="min-w-0 flex-1">
    <button type="button" aria-expanded={expanded} aria-controls={`${section}-list`}
      className="flex min-h-8 w-full items-center gap-1.5 rounded-control text-start hover:text-ink" onClick={() => onToggle(section)}>
      <Chevron size={13} aria-hidden="true" />{children}
    </button>
  </h2>;
}

const DRAG_FORMAT = "application/x-exp-code-conversation";
const dropActions = [
  { action: "archive", label: "classic.projects.archive", Icon: Archive },
  { action: "delete", label: "classic.projects.delete", Icon: Trash2 },
] as const;
const threadActions = [
  { action: "fork", label: "classic.projects.fork", Icon: GitFork },
  { action: "refresh-connectors", label: "classic.projects.refreshConnectors", Icon: RefreshCw },
  ...dropActions,
] as const;

function dismissThreadPopover(container: Element | null) {
  container?.querySelector<HTMLElement>(".thread-action-popover:popover-open")?.hidePopover();
}

export function ProjectList({ projects, conversations, connectors, selectedId, draft, runningId, onOpen, onCreate, onFocusDraft, onSelect, onAction, onMove, after }: Props & {
  /** More groups under Chats in the same list (Cloud). */
  after?: ReactNode;
}) {
  const t = useT();
  const [expanded, setExpanded] = useState({ projects: true, chats: true });
  const [collapsedProjects, setCollapsedProjects] = useState<Set<string>>(() => new Set());
  const [dragId, setDragId] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const draggedThread = dragId ? conversations.find((thread) => thread.id === dragId) : undefined;
  function endDrag() {
    setDragId(null); setHover(null);
  }
  function accepts(event: DragEvent) {
    return dragId !== null && event.dataTransfer.types.includes(DRAG_FORMAT);
  }
  function drop(event: DragEvent, action: "archive" | "delete") {
    event.preventDefault();
    if (!draggedThread || !accepts(event) || event.dataTransfer.getData(DRAG_FORMAT) !== draggedThread.id) return;
    endDrag();
    void onAction(draggedThread, action);
  }
  function dropEdge(event: DragEvent<HTMLLIElement>, target: Conversation): DropEdge | undefined {
    if (!accepts(event) || !draggedThread || draggedThread.temporary || target.temporary ||
      draggedThread.id === target.id || draggedThread.workspace !== target.workspace) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    return event.clientY < bounds.top + bounds.height / 2 ? "before" : "after";
  }
  function threadRow(thread: Conversation, index: number, siblings: Conversation[]) {
    const running = thread.id === runningId;
    const draggable = !running || !thread.temporary;
    const actionsId = `conversation-actions-${thread.id}`;
    const hasNewConnectors = connectors.some(row => row.connectionId && !thread.connectors?.some(choice => choice.id === row.id && choice.connectionId === row.connectionId));
    return <li key={thread.id} className={`thread-row ${thread.id === selectedId ? "current" : ""} ${dragId === thread.id ? "dragging" : ""}`}
      data-drop-edge={hover === `before-${thread.id}` ? "before" : hover === `after-${thread.id}` ? "after" : undefined}
      draggable={draggable} onDragStart={(event) => {
        if (!draggable) { event.preventDefault(); return; }
        event.dataTransfer.effectAllowed = "move";
        event.dataTransfer.setData(DRAG_FORMAT, thread.id);
        dismissThreadPopover(event.currentTarget.closest("nav"));
        setDragId(thread.id);
      }} onDragOver={(event) => {
        const edge = dropEdge(event, thread);
        if (!edge) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = "move";
        setHover(`${edge}-${thread.id}`);
      }} onDragLeave={(event) => {
        if (event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget)) return;
        setHover((current) => current?.endsWith(thread.id) ? null : current);
      }} onDrop={(event) => {
        const edge = dropEdge(event, thread);
        if (!edge || event.dataTransfer.getData(DRAG_FORMAT) !== dragId || !dragId) return;
        event.preventDefault();
        endDrag();
        void onMove(dragId, thread.id, edge);
      }} onDragEnd={endDrag}>
      <button className="project-thread"
          aria-keyshortcuts={thread.temporary ? undefined : "Alt+ArrowUp Alt+ArrowDown"}
          onKeyDown={(event) => {
            if (thread.temporary || !event.altKey || event.metaKey || event.ctrlKey || event.shiftKey || !["ArrowUp", "ArrowDown"].includes(event.key)) return;
            event.preventDefault();
            const up = event.key === "ArrowUp";
            const neighbor = siblings[index + (up ? -1 : 1)];
            if (neighbor) void onMove(thread.id, neighbor.id, up ? "before" : "after");
          }}
          aria-current={thread.id === selectedId ? "page" : undefined} title={thread.title} onClick={() => onSelect(thread)}>
          <span className="truncate">{thread.title}</span>
          {running && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-label={t("classic.projects.running")} />}
        </button>
      <button type="button" className="thread-more icon-button" aria-label={t("classic.projects.actionsFor", { title: thread.title })}
        disabled={running} popoverTarget={actionsId}><MoreHorizontal size={14} /></button>
      {!running && <div id={actionsId} popover="auto" role="group" aria-label={t("classic.projects.actionsFor", { title: thread.title })} className="thread-action-popover"
        onPointerMove={(event) => { event.currentTarget.dataset.input = "pointer"; }}
        onKeyDownCapture={(event) => { event.currentTarget.dataset.input = "keyboard"; }}
        onToggle={(event) => {
          delete event.currentTarget.dataset.input;
          if (event.newState === "open") event.currentTarget.querySelector("button")?.focus({ preventScroll: true });
        }}>
        <span className="thread-action-pointer" aria-hidden="true" />
        {threadActions.filter(item => item.action !== "refresh-connectors" || hasNewConnectors).map(({ action, label, Icon }) => <button key={action} type="button" className={`icon-button ${action}`}
          aria-label={t(label)} onClick={event => {
            dismissThreadPopover(event.currentTarget.closest("nav"));
            void onAction(thread, action);
          }}><Icon size={15} /><span role="tooltip" className="thread-action-label">{t(label)}</span></button>)}
      </div>}
    </li>;
  }
  function toggleSection(section: SidebarSection) {
    dismissThreadPopover(document.getElementById(`${section}-list`));
    if (draggedThread && section === (draggedThread.temporary ? "chats" : "projects")) endDrag();
    setExpanded((current) => ({ ...current, [section]: !current[section] }));
  }
  function toggleProject(project: string) {
    setCollapsedProjects((current) => {
      const next = new Set(current);
      if (next.has(project)) next.delete(project);
      else next.add(project);
      return next;
    });
  }
  async function openFolder() {
    const project = await onOpen();
    if (!project) return;
    setExpanded((current) => ({ ...current, projects: true }));
    setCollapsedProjects((current) => {
      if (!current.has(project)) return current;
      const next = new Set(current);
      next.delete(project);
      return next;
    });
  }
  const chats = conversations.filter((thread) => thread.temporary && !thread.archived);
  const threads = new Map(projects.map((project) => [project, [] as Conversation[]]));
  for (const thread of conversations) if (!thread.temporary && !thread.archived) threads.get(thread.workspace)?.push(thread);
  const names = projects.map(folderName);
  const draftRow = <li className="thread-row current"><button type="button" className="project-thread" aria-current="page"
    onClick={onFocusDraft}>{t("classic.app.newConversation")}</button></li>;
  return <>
    <nav aria-label={t("classic.projects.conversations")} className="sidebar-navigation">
      <section className="sidebar-group" aria-labelledby="projects-heading">
        <div className="sidebar-group-heading">
          <SectionToggle section="projects" expanded={expanded.projects} onToggle={toggleSection}>{t("classic.projects.projects")}</SectionToggle>
          <button type="button" className="icon-button" aria-label={t("classic.projects.addProject")} title={t("classic.projects.addProject")} onClick={() => void openFolder()}><Plus size={16} /></button>
        </div>
        <div id="projects-list" className="sidebar-group-list" hidden={!expanded.projects}>
          {projects.map((project, index) => {
            const name = names[index]!;
            const label = names.indexOf(name) === names.lastIndexOf(name) ? name : project;
            const closed = collapsedProjects.has(project);
            return <section key={project} aria-label={label} className="project-group">
              <div className="project-heading">
                <button className="project-toggle" aria-expanded={!closed} title={project} onClick={() => toggleProject(project)}>
                  {closed ? <ChevronRight size={12} /> : <ChevronDown size={12} />}
                  {closed ? <Folder size={15} /> : <FolderOpen size={15} />}
                  <span className="truncate">{label}</span>
                </button>
                <button className="project-add icon-button" aria-label={t("classic.projects.newConversationIn", { name: label })} title={t("classic.app.newConversation")} onClick={() => {
                  if (closed) toggleProject(project);
                  onCreate(project);
                }}><Plus size={15} /></button>
              </div>
              {!closed && <ul className="project-threads" aria-label={t("classic.projects.conversationsIn", { name: label })}>
                {draft?.project === project && draftRow}
                {sidebarOrder(threads.get(project) ?? []).map(threadRow)}
              </ul>}
            </section>;
          })}
        </div>
      </section>
      <section className="sidebar-group" aria-labelledby="chats-heading">
        <div className="sidebar-group-heading">
          <SectionToggle section="chats" expanded={expanded.chats} onToggle={toggleSection}>{t("classic.projects.chats")}</SectionToggle>
          <button type="button" className="icon-button" aria-label={t("classic.projects.newChat")} title={t("classic.projects.newChat")} onClick={() => {
            setExpanded((current) => ({ ...current, chats: true }));
            onCreate();
          }}><SquarePen size={15} /></button>
        </div>
        <div id="chats-list" className="sidebar-group-list" hidden={!expanded.chats}>
          {(chats.length > 0 || draft?.project === null) && <ul aria-label={t("classic.projects.chatsWithoutProject")}>
            {draft?.project === null && draftRow}{sidebarOrder(chats).map(threadRow)}
          </ul>}
        </div>
      </section>
      {after}
    </nav>
    {draggedThread && draggedThread.id !== runningId && <section className="thread-actions" aria-label={t("classic.projects.conversationActionsFor", { title: draggedThread.title })}>
      <div className="thread-action-heading"><span>{draggedThread.title}</span></div>
      <div className="thread-action-options">{dropActions.map(({ action, label, Icon }) => (
        <button key={action} type="button"
          className={`thread-action ${action} ${hover === action ? "over" : ""}`}
          onDrop={(event) => drop(event, action)} onDragOver={(event) => {
            if (!accepts(event)) return;
            event.preventDefault(); event.dataTransfer.dropEffect = "move"; setHover(action);
          }} onDragLeave={() => setHover(null)}>
          <Icon size={17} />{t(label)}
        </button>
      ))}</div>
    </section>}
  </>;
}
