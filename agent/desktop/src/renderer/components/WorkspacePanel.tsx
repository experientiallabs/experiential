import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { FileText } from "lucide-react";
import type { SkillRef } from "../../shared.js";
import { SkillsPanel } from "./SkillsPanel.js";
import { useT } from "../crew/locales/use-locale.js";

const tabs = ["skills", "files"] as const;

export function WorkspacePanel({ id, files, changed, live, openFile, canRun, launch }: {
  id: string | null; files: { path: string }[]; changed: ReadonlySet<string>; live: boolean; openFile: (path: string) => void;
  canRun: boolean; launch: (skill: SkillRef) => void;
}) {
  const t = useT();
  const [tab, setTab] = useState<typeof tabs[number]>("skills");
  // Bring Files forward when a running agent changes a file in the open conversation, not when history loads.
  // The change can arrive in the same update as the run's end, so a run that was live a moment ago counts too.
  const seen = useRef<{ id: string | null; changed: number; live: boolean }>({ id, changed: changed.size, live });
  useEffect(() => {
    const previous = seen.current;
    seen.current = { id, changed: changed.size, live };
    if ((live || previous.live) && previous.id === id && changed.size > previous.changed) setTab("files");
  }, [id, changed.size, live]);
  const ordered = [...files].sort((a, b) => Number(changed.has(b.path)) - Number(changed.has(a.path)));
  const [managing, setManaging] = useState(false);
  const bar = useRef<HTMLDivElement>(null);
  function navigate(event: KeyboardEvent<HTMLButtonElement>) {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === "Home" ? "skills" : event.key === "End" ? "files" : tab === "files" ? "skills" : "files";
    setTab(next);
    bar.current?.querySelector<HTMLButtonElement>(`#workspace-tab-${next}`)?.focus();
  }
  return <>
    <div className="workspace-tabbar">
      <div role="tablist" aria-label={t("classic.workspace.tools")} ref={bar} className="workspace-tabs">
        {tabs.map((value) => <button role="tab" key={value} id={`workspace-tab-${value}`} aria-selected={tab === value} aria-controls={`workspace-${value}`} tabIndex={tab === value ? 0 : -1} onClick={() => setTab(value)} onKeyDown={navigate}>
          {value === "skills" ? t("classic.workspace.skills") : t("classic.workspace.files")}{value === "files" && changed.size > 0 && <span className="tab-count" aria-hidden>{changed.size}</span>}
        </button>)}
      </div>
      {tab === "skills" && <button className="skill-manage" aria-haspopup="dialog" aria-label={t("classic.workspace.manageSkills")} onClick={() => setManaging(true)}>{t("classic.workspace.manage")}</button>}
    </div>
    <div hidden={tab !== "skills"} role="tabpanel" tabIndex={0} id="workspace-skills" aria-labelledby="workspace-tab-skills" className="workspace-pane">
      {tab === "skills" && <SkillsPanel key={id ?? "new"} id={id} canRun={canRun} launch={launch} managing={managing} closeManager={() => setManaging(false)} />}
    </div>
    <div hidden={tab !== "files"} role="tabpanel" tabIndex={0} id="workspace-files" aria-labelledby="workspace-tab-files" className="workspace-pane">
      {files.length > 0 && <p className="files-summary">{t("classic.workspace.filesHere", { count: files.length })}{changed.size > 0 && <> · {t("classic.workspace.changedHere", { count: changed.size })}</>}</p>}
      {files.length ? ordered.map((file) => <button className="file-item" key={file.path} title={file.path} onClick={() => openFile(file.path)}><FileText size={14} className="shrink-0 text-muted" /><span className="truncate">{file.path}</span>{changed.has(file.path) && <span className="file-changed" aria-hidden>{t("classic.workspace.changed")}</span>}</button>) : <p className="mt-1 text-xs leading-5 text-muted">{t("classic.workspace.empty")}</p>}
    </div>
  </>;
}
