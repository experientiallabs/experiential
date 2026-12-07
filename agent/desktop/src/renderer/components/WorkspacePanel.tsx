import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { BookOpen, ChartColumn, Database, File, FileSpreadsheet, FileText, FolderOpen, NotebookPen, Play, Plus, Presentation } from "lucide-react";
import type { SkillRef, SkillScope, SkillSummary } from "../../shared.js";
import { SkillEditor } from "./SkillEditor.js";

const tabs = ["skills", "files"] as const;
const groups: { scope: SkillScope; label: string }[] = [{ scope: "chat", label: "This chat" }, { scope: "app", label: "All chats" }, { scope: "builtin", label: "Built-in" }];
const builtins: Record<string, { title: string; Icon: typeof File }> = {
  charts: { title: "Charts", Icon: ChartColumn }, "data-analysis": { title: "Data analysis", Icon: Database },
  docx: { title: "Word documents", Icon: FileText }, pdf: { title: "PDF", Icon: File },
  pptx: { title: "Presentations", Icon: Presentation }, xlsx: { title: "Spreadsheets", Icon: FileSpreadsheet },
};
function appearance(skill: SkillSummary) {
  return (skill.scope === "builtin" && builtins[skill.name]) || {
    title: skill.name.replace(/-/g, " ").replace(/^./, (letter) => letter.toUpperCase()), Icon: NotebookPen,
  };
}

function Skills({ id, canRun, hasPrompt, launch }: {
  id: string | null; canRun: boolean; hasPrompt: boolean; launch: (skill: SkillRef) => void;
}) {
  const [skills, setSkills] = useState<SkillSummary[]>([]);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  const [editor, setEditor] = useState<SkillSummary | "new" | null>(null);
  useEffect(() => {
    let current = true;
    window.desktop.skills(id).then((next) => { if (current) { setSkills(next); setError(""); } })
      .catch((failure: Error) => { if (current) setError(failure.message); });
    return () => { current = false; };
  }, [id, revision]);

  return <>
    <div className="skill-library-header"><h2>Skill library</h2><button className="button" onClick={() => setEditor("new")}><Plus size={14} />Add skill</button></div>
    <p className="skill-hint">{hasPrompt ? "Run a skill with the message in your composer." : id ? "Run a skill in this conversation." : "Run a skill to start a temporary chat."}</p>
    {error && <div role="alert" className="skill-hint text-danger">{error} <button className="underline" onClick={() => setRevision((value) => value + 1)}>Retry</button></div>}
    {groups.map(({ scope, label }) => {
      const entries = skills.filter((skill) => skill.scope === scope);
      return entries.length ? <section className="skill-group" aria-label={label} key={scope}>
        <h3 className="mono-label">{label}</h3>
        {entries.map((skill) => {
          const { title, Icon } = appearance(skill);
          return <div className="skill-row" key={skill.name}>
            <button className="skill-detail" aria-label={`Open ${title}`} title={skill.description} onClick={() => setEditor(skill)}>
              <span className="skill-icon"><Icon size={16} /></span><span className="min-w-0"><strong>{title}</strong><small>{skill.description}</small></span>
            </button>
            <button className="skill-run" aria-label={`Run ${title}`} title={`Run ${title}${hasPrompt ? " with your message" : ""}`} disabled={!canRun} onClick={() => launch({ name: skill.name, scope })}><Play size={13} /></button>
          </div>;
        })}
      </section> : null;
    })}
    {editor && <SkillEditor id={id} existing={editor === "new" ? undefined : editor} close={() => setEditor(null)} changed={() => setRevision((value) => value + 1)} />}
  </>;
}

export function WorkspacePanel({ id, files, openFile, canRun, hasPrompt, launch }: {
  id: string | null; files: { path: string }[]; openFile: (path: string) => void;
  canRun: boolean; hasPrompt: boolean; launch: (skill: SkillRef) => void;
}) {
  const [tab, setTab] = useState<typeof tabs[number]>("skills");
  const bar = useRef<HTMLDivElement>(null);
  function navigate(event: KeyboardEvent<HTMLButtonElement>) {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === "Home" ? "skills" : event.key === "End" ? "files" : tab === "files" ? "skills" : "files";
    setTab(next);
    bar.current?.querySelector<HTMLButtonElement>(`#workspace-tab-${next}`)?.focus();
  }
  return <aside id="workspace-panel" aria-label="Workspace" className="workspace-panel">
    <div role="tablist" aria-label="Workspace tools" ref={bar} className="workspace-tabs">
      {tabs.map((value) => <button role="tab" key={value} id={`workspace-tab-${value}`} aria-selected={tab === value} aria-controls={`workspace-${value}`} tabIndex={tab === value ? 0 : -1} onClick={() => setTab(value)} onKeyDown={navigate}>
        {value === "skills" ? <><BookOpen size={15} />Skills</> : <><FolderOpen size={15} />Workspace files</>}
      </button>)}
    </div>
    <div hidden={tab !== "skills"} role="tabpanel" tabIndex={0} id="workspace-skills" aria-labelledby="workspace-tab-skills" className="workspace-pane">
      <Skills key={id ?? "new"} id={id} canRun={canRun} hasPrompt={hasPrompt} launch={launch} />
    </div>
    <div hidden={tab !== "files"} role="tabpanel" tabIndex={0} id="workspace-files" aria-labelledby="workspace-tab-files" className="workspace-pane">
      <div className="skill-library-header"><h2>Workspace files</h2><span className="text-xs text-muted">{files.length}</span></div>
      {files.length ? files.map((file) => <button className="file-item" key={file.path} title={file.path} onClick={() => openFile(file.path)}><FileText size={14} className="shrink-0 text-muted" /><span className="truncate">{file.path}</span></button>) : <p className="skill-hint">Files appear here after the agent starts working.</p>}
    </div>
  </aside>;
}
