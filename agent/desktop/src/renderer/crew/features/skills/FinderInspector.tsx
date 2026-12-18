import { useEffect, useRef, useState, type PointerEvent } from "react";
import { Trash2, X } from "lucide-react";
import { originOf, problemText, skillsApi, usageLine, useSkillsData, type Snapshot } from "./api.js";
import type { ActiveSkill } from "./Finder.js";
import { Warnings } from "./SkillDialogs.js";
import { SkillSwitch } from "./SkillsTab.js";
import type { useSkillDialogs } from "./useSkillDialogs.js";
import { DepartmentsPicker } from "./FinderDepartments.js";

const WIDTH_KEY = "exp-code.skill-finder.inspector-width";
const clampWidth = (value: number) => Math.min(640, Math.max(280, Math.round(value)));
const savedWidth = () => { try { return clampWidth(Number(localStorage.getItem(WIDTH_KEY)) || 380); } catch { return 380; } };

/** The right pane: a skill's header, warnings, files, preview and editor, and who has it. */
export function FinderInspector({ item, snapshot, file, setFile, close, say, dialogs, remove, duplicate }: {
  item: ActiveSkill; snapshot: Snapshot; file: string; setFile: (path: string) => void; close: () => void;
  say: (text: string, error?: boolean) => void; dialogs: ReturnType<typeof useSkillDialogs>; remove: () => void; duplicate: () => void;
}) {
  const [width, setWidth] = useState(savedWidth);
  const { data, problem } = useSkillsData(() => skillsApi.read(item.key), [item.key]);
  const current = item.files.includes(file) ? file : "SKILL.md";
  const text = data?.files.find((entry) => entry.path === current)?.text;
  const [editing, setEditing] = useState<string | null>(null);
  const [newFile, setNewFile] = useState<string | null>(null);
  const editor = useRef<HTMLTextAreaElement>(null);
  const own = !item.readOnly && (item.section ?? "own") === "own";
  const folder = snapshot.folders.find((entry) => entry.location === item.location);
  const origin = originOf(item);
  useEffect(() => { setEditing(null); }, [current]);
  useEffect(() => { if (editing !== null) editor.current?.focus(); }, [editing !== null]);

  const run = (work: Promise<{ notice: string }>) => work.then((result) => { say(result.notice); return true; }, (error) => { say(problemText(error), true); return false; });
  async function save() {
    if (editing === null) return;
    const path = current;
    if (await run(skillsApi.saveFile(item.key, path, editing, item.sha))) setEditing(null);
  }
  function resize(event: PointerEvent<HTMLDivElement>) {
    const start = event.clientX, from = width;
    const move = (next: globalThis.PointerEvent) => setWidth(clampWidth(from + start - next.clientX));
    const up = (next: globalThis.PointerEvent) => {
      window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
      try { localStorage.setItem(WIDTH_KEY, String(clampWidth(from + start - next.clientX))); } catch { /* a preference only */ }
    };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
  }
  const targets = snapshot.folders.filter((entry) => !entry.readOnly && entry.location !== item.location);

  return <aside className="skill-finder-inspector" style={{ width }} aria-label={`${item.name} details`}>
    <div className="skill-finder-resize" role="separator" aria-orientation="vertical" aria-label="Resize preview" onPointerDown={resize} />
    <header className="skill-finder-inspector-head">
      <div className="min-w-0 flex-1"><h2 className="truncate">{item.name}</h2><p className="truncate text-xs text-muted" title={item.source}>{[folder?.label, origin.label].filter((part, index, all) => part && all.indexOf(part) === index).join(" · ")}</p></div>
      {!item.readOnly && <SkillSwitch on={item.on} label={`${item.on ? "Disable" : "Enable"} ${item.name}${item.forLocation ? " here" : ""}`} toggle={(on) => {
        if (on && !item.reviewed && !item.forLocation) return void dialogs.view(item, true);
        void run(skillsApi.setOn(item.key, on, item.forLocation ? { forLocation: item.forLocation } : {}));
      }} />}
      <button type="button" className="icon-button" aria-label="Close preview" onClick={close}><X size={15} /></button>
    </header>
    <div className="skill-finder-inspector-body">
      <p className="text-[13px] leading-5">{item.description}</p>
      <p className="text-xs text-muted">{usageLine(item.usage)}</p>
      <Warnings warnings={item.warnings} />
      {item.plugin && own && <div className="skill-finder-callout">
        <span>Part of the plugin {item.plugin}.</span>
        <span className="flex gap-2">
          <button type="button" className="button" onClick={() => void run(skillsApi.setPlugin(item.location, item.plugin!, !item.on))}>{item.on ? "Turn plugin off here" : "Turn plugin on here"}</button>
          <button type="button" className="button" data-danger="" onClick={() => dialogs.confirm(`Remove the plugin ${item.plugin}?`, "Removes all of its skills from this folder. Cmd Z puts them back.", "Remove plugin",
            async () => { await run(skillsApi.removePlugin(item.location, item.plugin!)); })}>Remove plugin</button>
        </span>
      </div>}
      {!item.reviewed && <p className="text-xs text-muted">Off until you review it.<button type="button" className="skills-link ml-2" onClick={() => void dialogs.view(item, true)}>Review</button></p>}
      {item.origin === "found" && <div className="skill-finder-callout">
        <span>Found on this computer. Add it to your library to assign or edit it.</span>
        <button type="button" className="button" onClick={() => void run(skillsApi.transfer([item.key], "library", "copy"))}>Add to library</button>
      </div>}
      <section aria-label="Files">
        <h3>Files</h3>
        {item.files.map((path) => <div key={path} className="skill-finder-tree-row" aria-current={path === current ? "true" : undefined}>
          <button type="button" className="min-w-0 flex-1 truncate text-left" onClick={() => setFile(path)}>{path}</button>
          {own && path !== "SKILL.md" && <button type="button" className="icon-button" aria-label={`Delete ${path}`} onClick={() => dialogs.confirm(`Delete ${path}?`, "Cmd Z puts it back.", "Delete",
            async () => { await run(skillsApi.saveFile(item.key, path, null)); setFile("SKILL.md"); })}><Trash2 size={12} /></button>}
        </div>)}
        {own && (newFile === null ? <button type="button" className="skills-link mt-1" onClick={() => setNewFile("")}>New file</button>
          : <form className="mt-1 flex gap-2" onSubmit={(event) => { event.preventDefault(); const path = newFile.trim(); if (path) void run(skillsApi.saveFile(item.key, path, "")).then((ok) => { if (ok) { setNewFile(null); setFile(path); } }); }}>
            <input autoFocus className="skills-input flex-1 font-mono" placeholder="references/notes.md" aria-label="New file path" value={newFile} onChange={(event) => setNewFile(event.target.value)}
              onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); setNewFile(null); } }} />
            <button type="submit" className="button">Add</button></form>)}
      </section>
      <section aria-label="Preview">
        <div className="flex items-center"><h3>{current}</h3>
          {own && editing === null && text !== undefined && <button type="button" className="skills-link ml-auto" onClick={() => setEditing(text)}>Edit</button>}
          {editing !== null && <span className="ml-auto flex gap-2"><button type="button" className="skills-link" onClick={() => setEditing(null)}>Cancel</button><button type="button" className="skills-link" onClick={() => void save()}>Save</button></span>}
        </div>
        {editing !== null
          ? <textarea ref={editor} className="skills-editor" aria-label={`Edit ${current}`} value={editing} onChange={(event) => setEditing(event.target.value)}
            onKeyDown={(event) => { if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") { event.preventDefault(); void save(); } if (event.key === "Escape") { event.stopPropagation(); setEditing(null); } }} />
          : <pre className="skills-pre" tabIndex={0}>{problem ?? text ?? "Loading..."}</pre>}
      </section>
      {item.location === "library" && <DepartmentsPicker name={item.name} grants={snapshot.grants ?? {}}
        setGrant={(departmentId, granted) => void run(skillsApi.setGrant(departmentId, item.name, granted).then(() => ({ notice: "" })))} />}
      <section aria-label="Available to">
        <h3>Available to</h3>
        {item.location === "library" && item.availability ? item.availability.map((entry) => <div key={entry.location} className="skill-finder-tree-row">
          <span className="flex-1 truncate">{entry.label}</span>
          <SkillSwitch on={entry.state === "on"} label={`Use ${item.name} on ${entry.label}`} disabled={!item.on} toggle={(on) => void run(entry.state === "unassigned"
            ? skillsApi.assign(entry.location, item.name, on) : skillsApi.setOn(item.key, on, { forLocation: entry.location }))} />
        </div>) : <p className="text-xs text-muted">{item.origin === "found" || item.origin === "builtin" ? "No bot until you copy it to one." : `Only ${folder?.label ?? "this bot"}.`}</p>}
        {item.location === "library" && !item.on && <p className="text-xs text-muted">Off in the library, so no bot has it.</p>}
        {targets.length > 0 && <select className="skills-select mt-2" aria-label="Copy to" value="" onChange={(event) => { if (event.target.value) void run(skillsApi.transfer([item.key], event.target.value, "copy")); }}>
          <option value="">Copy to...</option>
          {targets.map((entry) => <option key={entry.location} value={entry.location}>{entry.label}</option>)}
        </select>}
      </section>
    </div>
    <footer className="skill-finder-inspector-foot">
      {item.origin === "found" && <button type="button" className="button" onClick={() => void skillsApi.reveal(item.key).catch((error) => say(problemText(error), true))}>Show in folder</button>}
      {own && <button type="button" className="button" onClick={duplicate}>Duplicate</button>}
      {own && <button type="button" className="button ml-auto" data-danger="" onClick={remove}>Remove</button>}
    </footer>
  </aside>;
}
