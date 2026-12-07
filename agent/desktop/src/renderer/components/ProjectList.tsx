import { useState } from "react";
import { ChevronDown, ChevronRight, Folder, FolderOpen, FolderPlus, Plus } from "lucide-react";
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
}

export function ProjectList({ projects, conversations, selectedId, runningId, onOpen, onCreate, onSelect }: Props) {
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set());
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
  for (const thread of conversations) threads.get(thread.workspace)?.push(thread);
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
            {threads.get(project)?.map((thread) => <li key={thread.id}>
              <button className={`conversation-item project-thread ${thread.id === selectedId ? "selected" : ""}`}
                aria-current={thread.id === selectedId ? "page" : undefined} title={thread.title} onClick={() => onSelect(thread)}>
                <span className="truncate">{thread.title}</span>
                {thread.id === runningId && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-label="Running" />}
              </button>
            </li>)}
          </ul>}
        </section>;
      })}
    </nav>
  </>;
}
