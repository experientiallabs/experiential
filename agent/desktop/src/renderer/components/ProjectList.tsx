import { useEffect, useRef, useState, type DragEvent } from "react";
import { Archive, ArchiveRestore, ChevronDown, ChevronRight, Folder, FolderOpen, FolderPlus, MoreHorizontal, Plus, Trash2, X } from "lucide-react";
import type { Conversation } from "../../shared.js";

export function folderName(path: string): string {
  return path.split("/").filter(Boolean).at(-1) ?? path;
}

interface Props {
  projects: string[];
  conversations: Conversation[];
  selectedId: string | null;
  runningId?: string;
  onOpen: () => Promise<string | null>;
  onCreate: (project: string) => void;
  onSelect: (conversation: Conversation) => void;
  onAction: (thread: Conversation, action: "archive" | "restore" | "delete") => Promise<void>;
}

const DRAG_FORMAT = "application/x-exp-code-conversation";

export function ProjectList({ projects, conversations, selectedId, runningId, onOpen, onCreate, onSelect, onAction }: Props) {
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set());
  const [showArchive, setShowArchive] = useState(false);
  const [dragId, setDragId] = useState<string | null>(null);
  const [menuId, setMenuId] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const firstAction = useRef<HTMLButtonElement>(null);
  const menuTrigger = useRef<HTMLButtonElement | null>(null);
  const target = conversations.find((thread) => thread.id === (dragId ?? menuId));
  useEffect(() => { if (menuId) firstAction.current?.focus(); }, [menuId]);
  function clearActions() {
    setDragId(null); setMenuId(null); setHover(null);
  }
  function activate(thread: Conversation, action: "archive" | "restore" | "delete") {
    clearActions();
    void onAction(thread, action);
  }
  function accepts(event: DragEvent) {
    return dragId !== null && event.dataTransfer.types.includes(DRAG_FORMAT);
  }
  function drop(event: DragEvent, action: "archive" | "restore" | "delete") {
    event.preventDefault();
    if (target && accepts(event) && event.dataTransfer.getData(DRAG_FORMAT) === target.id) activate(target, action);
  }
  function threadRow(thread: Conversation) {
    const running = thread.id === runningId;
    return <li key={thread.id} className={`thread-row ${thread.id === selectedId ? "current" : ""} ${dragId === thread.id ? "dragging" : ""}`}
      draggable={!running} onDragStart={(event) => {
        if (running) { event.preventDefault(); return; }
        event.dataTransfer.effectAllowed = "move";
        event.dataTransfer.setData(DRAG_FORMAT, thread.id);
        setMenuId(null); setDragId(thread.id);
      }} onDragEnd={clearActions}>
      {thread.archived ? <span className="archived-thread" title={thread.title}><span>{thread.title}</span><small>{folderName(thread.workspace)}</small></span> :
        <button className={`conversation-item project-thread ${thread.id === selectedId ? "selected" : ""}`}
          aria-current={thread.id === selectedId ? "page" : undefined} title={thread.title} onClick={() => onSelect(thread)}>
          <span className="truncate">{thread.title}</span>
          {running && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-label="Running" />}
        </button>}
      <button className="thread-more icon-button" aria-label={`Actions for ${thread.title}`} disabled={running} onClick={(event) => {
        menuTrigger.current = event.currentTarget; setMenuId(thread.id);
      }}><MoreHorizontal size={14} /></button>
    </li>;
  }
  function toggle(project: string) {
    setCollapsed((current) => {
      const next = new Set(current);
      if (next.has(project)) next.delete(project);
      else next.add(project);
      return next;
    });
  }
  async function openFolder() {
    const project = await onOpen();
    if (project) setCollapsed((current) => {
      if (!current.has(project)) return current;
      const next = new Set(current);
      next.delete(project);
      return next;
    });
  }
  const threads = new Map(projects.map((project) => [project, [] as Conversation[]]));
  const archived = conversations.filter((thread) => thread.archived);
  for (const thread of conversations) if (!thread.archived) threads.get(thread.workspace)?.push(thread);
  const names = projects.map(folderName);
  return <>
    <button className="button mt-5 w-full justify-start" onClick={() => void openFolder()}><FolderPlus size={15} />Open project</button>
    <p className="mono-label mb-2 mt-7 px-2">Projects</p>
    <nav aria-label="Projects" className="min-h-0 flex-1 overflow-y-auto">
      {projects.map((project, index) => {
        const name = names[index]!;
        const label = names.indexOf(name) === names.lastIndexOf(name) ? name : project;
        const closed = collapsed.has(project);
        return <section key={project} aria-label={label} className="project-group">
          <div className="project-heading">
            <button className="project-toggle" aria-expanded={!closed} title={project} onClick={() => toggle(project)}>
              {closed ? <ChevronRight size={12} /> : <ChevronDown size={12} />}
              {closed ? <Folder size={15} /> : <FolderOpen size={15} />}
              <span className="truncate">{label}</span>
            </button>
            <button className="project-add icon-button" aria-label={`New conversation in ${label}`} title="New conversation" onClick={() => {
              if (closed) toggle(project);
              onCreate(project);
            }}><Plus size={15} /></button>
          </div>
          {!closed && <ul className="project-threads" aria-label={`Conversations in ${label}`}>
            {threads.get(project)?.map(threadRow)}
          </ul>}
        </section>;
      })}
      {archived.length > 0 && <section className="archived-section">
        <button className="project-toggle w-full" aria-expanded={showArchive} onClick={() => setShowArchive(!showArchive)}>
          {showArchive ? <ChevronDown size={12} /> : <ChevronRight size={12} />}<Archive size={14} />Archived
          <span className="archive-count">{archived.length}</span>
        </button>
        {showArchive && <ul aria-label="Archived conversations" className="project-threads">{archived.map(threadRow)}</ul>}
      </section>}
    </nav>
    {target && <section className="thread-actions" aria-label={`Conversation actions for ${target.title}`}
      onKeyDown={(event) => { if (event.key === "Escape") { clearActions(); menuTrigger.current?.focus(); } }}>
      <div className="thread-action-heading"><span>{target.title}</span>
        {!dragId && <button aria-label="Close conversation actions" onClick={() => { clearActions(); menuTrigger.current?.focus(); }}><X size={13} /></button>}
      </div>
      <div className="thread-action-options">{([target.archived ? "restore" : "archive", "delete"] as const).map((action, index) => {
        const Icon = action === "delete" ? Trash2 : action === "restore" ? ArchiveRestore : Archive;
        const label = action === "delete" ? "Delete" : action === "restore" ? "Restore" : "Archive";
        return <button key={action} ref={index === 0 ? firstAction : undefined} type="button"
          className={`thread-action ${action} ${hover === action ? "over" : ""}`}
          onClick={() => activate(target, action)} onDragOver={(event) => {
            if (!accepts(event)) return;
            event.preventDefault(); event.dataTransfer.dropEffect = "move"; setHover(action);
          }} onDragLeave={() => setHover(null)} onDrop={(event) => drop(event, action)}>
          <Icon size={17} />{label}
        </button>;
      })}</div>
    </section>}
  </>;
}
