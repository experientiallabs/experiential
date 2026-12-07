import { useRef, useState, type KeyboardEvent } from "react";
import { FileText } from "lucide-react";
import type { SkillRef } from "../../shared.js";
import { SkillsPanel } from "./SkillsPanel.js";

const tabs = ["skills", "files"] as const;

export function WorkspacePanel({ id, files, openFile, canRun, launch }: {
  id: string | null; files: { path: string }[]; openFile: (path: string) => void;
  canRun: boolean; launch: (skill: SkillRef) => void;
}) {
  const [tab, setTab] = useState<typeof tabs[number]>("skills");
  const [managing, setManaging] = useState(false);
  const bar = useRef<HTMLDivElement>(null);
  function navigate(event: KeyboardEvent<HTMLButtonElement>) {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === "Home" ? "skills" : event.key === "End" ? "files" : tab === "files" ? "skills" : "files";
    setTab(next);
    bar.current?.querySelector<HTMLButtonElement>(`#workspace-tab-${next}`)?.focus();
  }
  return <aside id="workspace-panel" aria-label="Workspace" className="workspace-panel">
    <div className="workspace-tabbar">
      <div role="tablist" aria-label="Workspace tools" ref={bar} className="workspace-tabs">
        {tabs.map((value) => <button role="tab" key={value} id={`workspace-tab-${value}`} aria-selected={tab === value} aria-controls={`workspace-${value}`} tabIndex={tab === value ? 0 : -1} onClick={() => setTab(value)} onKeyDown={navigate}>
          {value === "skills" ? "Skills" : "Files"}
        </button>)}
      </div>
      {tab === "skills" && <button className="skill-manage" aria-haspopup="dialog" aria-label="Manage skills" onClick={() => setManaging(true)}>Manage</button>}
    </div>
    <div hidden={tab !== "skills"} role="tabpanel" tabIndex={0} id="workspace-skills" aria-labelledby="workspace-tab-skills" className="workspace-pane">
      {tab === "skills" && <SkillsPanel key={id ?? "new"} id={id} canRun={canRun} launch={launch} managing={managing} closeManager={() => setManaging(false)} />}
    </div>
    <div hidden={tab !== "files"} role="tabpanel" tabIndex={0} id="workspace-files" aria-labelledby="workspace-tab-files" className="workspace-pane">
      <div className="files-heading"><h2>Files</h2><span className="text-xs text-muted">{files.length}</span></div>
      {files.length ? files.map((file) => <button className="file-item" key={file.path} title={file.path} onClick={() => openFile(file.path)}><FileText size={14} className="shrink-0 text-muted" /><span className="truncate">{file.path}</span></button>) : <p className="mt-1 text-xs leading-5 text-muted">Files appear here after the agent starts working.</p>}
    </div>
  </aside>;
}
