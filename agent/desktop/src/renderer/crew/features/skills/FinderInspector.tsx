import { useEffect, useRef, useState, type DragEvent, type PointerEvent } from "react";
import { Trash2, X } from "lucide-react";
import { originOf, problemText, skillsApi, usageLine, useSkillsData, type Snapshot } from "./api.js";
import type { ActiveSkill } from "./Finder.js";
import { Warnings } from "./SkillDialogs.js";
import { SkillSwitch } from "./SkillsTab.js";
import { switchLabel } from "./FinderCanvas.js";
import { inlineSign, Select } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import type { useSkillDialogs } from "./useSkillDialogs.js";
import { DepartmentsPicker } from "./FinderDepartments.js";
import { SkillName, titleOf } from "./SkillName.js";
import { SkillFacts } from "./SkillFacts.js";
import { hasFiles, readDrop } from "./finder-drop.js";

/** Scripts and programs never join a skill: skills are instructions only. */
const SCRIPT_FILE = /\.(?:sh|bash|zsh|py|js|mjs|cjs|ts|rb|pl|php|ps1|bat|cmd|exe|command|scpt)$/i;

const WIDTH_KEY = "exp-code.skill-finder.inspector-width";
const clampWidth = (value: number) => Math.min(640, Math.max(280, Math.round(value)));
const savedWidth = () => { try { return clampWidth(Number(localStorage.getItem(WIDTH_KEY)) || 380); } catch { return 380; } };

/** The right pane: a skill's header, warnings, files, preview and editor, and who has it. */
export function FinderInspector({ item, snapshot, file, setFile, close, say, dialogs, remove, duplicate }: {
  item: ActiveSkill; snapshot: Snapshot; file: string; setFile: (path: string) => void; close: () => void;
  say: (text: string, error?: boolean) => void; dialogs: ReturnType<typeof useSkillDialogs>; remove: () => void; duplicate: () => void;
}) {
  const t = useT();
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
  // The plugin's skills in this folder (the library's, for a shared row), and how this bot uses them.
  const pluginMembers = item.plugin ? snapshot.items.filter((entry) => entry.plugin === item.plugin && entry.location === item.location) : [];
  const pluginLive = pluginMembers.some((entry) => entry.on);
  const pluginOnHere = pluginMembers.some((entry) => entry.on && entry.availability?.find((place) => place.location === item.forLocation)?.state === "on");
  useEffect(() => { setEditing(null); }, [current]);
  useEffect(() => { if (editing !== null) editor.current?.focus(); }, [editing !== null]);

  const run = (work: Promise<{ notice: string }>) => work.then((result) => { say(result.notice); return true; }, (error) => { say(problemText(error), true); return false; });
  async function save() {
    if (editing === null) return;
    const path = current;
    if (await run(skillsApi.saveFile(item.key, path, editing, item.sha))) setEditing(null);
  }
  function resize(event: PointerEvent<HTMLDivElement>) {
    // The handle sits on the inspector's inline-start edge: dragging toward the start grows it (left in LTR, right in RTL).
    const start = event.clientX, from = width, sign = inlineSign(event.currentTarget);
    const move = (next: globalThis.PointerEvent) => setWidth(clampWidth(from + (start - next.clientX) * sign));
    const up = (next: globalThis.PointerEvent) => {
      window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
      try { localStorage.setItem(WIDTH_KEY, String(clampWidth(from + (start - next.clientX) * sign))); } catch { /* a preference only */ }
    };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
  }
  const targets = snapshot.folders.filter((entry) => !entry.readOnly && entry.location !== item.location);

  // Files dropped on an open skill of one's own become its files (text only: no scripts or binaries).
  const [dropping, setDropping] = useState(false);
  async function dropFiles(event: DragEvent<HTMLElement>) {
    event.preventDefault(); event.stopPropagation(); setDropping(false);
    const dropped = await readDrop(event.dataTransfer);
    const added: string[] = [], skipped: string[] = [];
    for (const entry of dropped) {
      const path = entry.path.replace(/\\/g, "/");
      if (entry.text === null || /(^|\/)skill\.md$/i.test(path) || SCRIPT_FILE.test(path)) { skipped.push(path); continue; }
      try { await skillsApi.saveFile(item.key, path, entry.text); added.push(path); } catch (error) { say(problemText(error), true); }
    }
    if (added.length) say(t("knowledge.skills.inspector.dropAdded", { list: added.join(", "), name: titleOf(item) }));
    if (skipped.length) say(t("knowledge.skills.inspector.dropSkipped", { list: skipped.join(", ") }), true);
  }
  const dropProps = own ? {
    "data-dropping": dropping ? "" : undefined,
    onDragOver: (event: DragEvent<HTMLElement>) => { if (hasFiles(event.dataTransfer)) { event.preventDefault(); event.stopPropagation(); setDropping(true); } },
    onDragLeave: (event: DragEvent<HTMLElement>) => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDropping(false); },
    onDrop: (event: DragEvent<HTMLElement>) => { if (hasFiles(event.dataTransfer)) void dropFiles(event); },
  } : {};

  return <aside className="skill-finder-inspector" style={{ width }} aria-label={t("knowledge.skills.inspector.details", { name: titleOf(item) })} {...dropProps}>
    <div className="skill-finder-resize" role="separator" aria-orientation="vertical" aria-label={t("knowledge.skills.inspector.resize")} onPointerDown={resize} />
    <header className="skill-finder-inspector-head">
      <div className="min-w-0 flex-1"><h2 className="truncate"><SkillName item={item} /></h2><p className="truncate text-xs text-muted" title={item.source}>{[folder?.label, origin.label].filter((part, index, all) => part && all.indexOf(part) === index).join(" · ")}</p></div>
      {!item.readOnly && <SkillSwitch on={item.on} label={switchLabel(item.on, titleOf(item), !!item.forLocation)} toggle={(on) => {
        if (on && !item.reviewed && !item.forLocation) return void dialogs.view(item, true);
        void run(skillsApi.setOn(item.key, on, item.forLocation ? { forLocation: item.forLocation } : {}));
      }} />}
      <button type="button" className="icon-button" aria-label={t("knowledge.skills.inspector.close")} onClick={close}><X size={15} /></button>
    </header>
    <div className="skill-finder-inspector-body">
      <p className="text-[13px] leading-5">{item.description}</p>
      {item.usage?.count ? <p className="text-xs text-muted">{usageLine(item.usage)}</p> : null}
      <SkillFacts item={item} />
      <Warnings warnings={item.warnings} />
      {item.plugin && item.forLocation && pluginMembers.length > 0 && <div className="skill-finder-callout">
        <span>{t("knowledge.skills.inspector.plugin", { plugin: item.plugin! })} {t("knowledge.skills.inspector.pluginCount", { count: pluginMembers.length })}</span>
        <SkillSwitch on={pluginOnHere} disabled={!pluginLive} label={t("knowledge.skills.inspector.pluginForBot", { bot: snapshot.folders.find((entry) => entry.location === item.forLocation)?.label ?? "" })}
          toggle={(on) => void run(skillsApi.setPlugin("library", item.plugin!, on, item.forLocation))} />
        {!pluginLive && <span className="text-xs text-muted">{t("knowledge.skills.inspector.pluginAllOff")}</span>}
      </div>}
      {item.plugin && own && <div className="skill-finder-callout">
        <span>{t("knowledge.skills.inspector.plugin", { plugin: item.plugin! })} {t("knowledge.skills.inspector.pluginCount", { count: pluginMembers.length })}</span>
        <span className="flex gap-2">
          <button type="button" className="button sm" onClick={() => void run(skillsApi.setPlugin(item.location, item.plugin!, !item.on))}>{t(item.on ? "knowledge.skills.inspector.pluginOff" : "knowledge.skills.inspector.pluginOn")}</button>
          <button type="button" className="button sm" data-danger="" onClick={() => dialogs.confirm(t("knowledge.skills.inspector.removePluginTitle", { plugin: item.plugin! }), t("knowledge.skills.inspector.removePluginDetail"), t("knowledge.skills.inspector.removePlugin"),
            async () => { await run(skillsApi.removePlugin(item.location, item.plugin!)); })}>{t("knowledge.skills.inspector.removePlugin")}</button>
        </span>
      </div>}
      {!item.reviewed && <p className="text-xs text-muted">{t("knowledge.skills.inspector.offUntilReview")}<button type="button" className="skills-link ms-2" onClick={() => void dialogs.view(item, true)}>{t("knowledge.skills.review")}</button></p>}
      {item.origin === "found" && <div className="skill-finder-callout">
        <span>{t("knowledge.skills.inspector.found")}</span>
        <button type="button" className="button sm" onClick={() => void run(skillsApi.transfer([item.key], "library", "copy"))}>{t("knowledge.skills.inspector.addToLibrary")}</button>
      </div>}
      <section aria-label={t("knowledge.skills.inspector.files")}>
        <h3>{t("knowledge.skills.inspector.files")}</h3>
        {item.files.map((path) => <div key={path} className="skill-finder-tree-row" aria-current={path === current ? "true" : undefined}>
          <button type="button" className="min-w-0 flex-1 truncate text-start" onClick={() => setFile(path)}>{path}</button>
          {own && path !== "SKILL.md" && <button type="button" className="icon-button" aria-label={t("knowledge.skills.inspector.deleteFile", { path })} onClick={() => dialogs.confirm(t("knowledge.skills.inspector.deleteFileTitle", { path }), t("knowledge.skills.finder.undoIt"), t("knowledge.delete"),
            async () => { await run(skillsApi.saveFile(item.key, path, null)); setFile("SKILL.md"); })}><Trash2 size={12} /></button>}
        </div>)}
        {own && (newFile === null ? <button type="button" className="skills-link mt-1" onClick={() => setNewFile("")}>{t("knowledge.skills.inspector.newFile")}</button>
          : <form className="mt-1 flex gap-2" onSubmit={(event) => { event.preventDefault(); const path = newFile.trim(); if (path) void run(skillsApi.saveFile(item.key, path, "")).then((ok) => { if (ok) { setNewFile(null); setFile(path); } }); }}>
            <input autoFocus className="skills-input flex-1 font-mono" placeholder={t("knowledge.skills.inspector.newFilePlaceholder")} aria-label={t("knowledge.skills.inspector.newFilePath")} value={newFile} onChange={(event) => setNewFile(event.target.value)}
              onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); setNewFile(null); } }} />
            <button type="submit" className="button sm">{t("knowledge.add")}</button></form>)}
      </section>
      <section aria-label={t("knowledge.skills.inspector.preview")}>
        <div className="flex items-center"><h3>{current}</h3>
          {own && editing === null && text !== undefined && <button type="button" className="skills-link ms-auto" onClick={() => setEditing(text)}>{t("common.edit")}</button>}
          {editing !== null && <span className="ms-auto flex gap-2"><button type="button" className="skills-link" onClick={() => setEditing(null)}>{t("common.cancel")}</button><button type="button" className="skills-link" onClick={() => void save()}>{t("common.save")}</button></span>}
        </div>
        {editing !== null
          ? <textarea ref={editor} className="skills-editor" aria-label={t("knowledge.skills.inspector.editFile", { file: current })} value={editing} onChange={(event) => setEditing(event.target.value)}
            onKeyDown={(event) => { if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") { event.preventDefault(); void save(); } if (event.key === "Escape") { event.stopPropagation(); setEditing(null); } }} />
          : <pre className="skills-pre" tabIndex={0}>{problem ?? text ?? t("knowledge.loading")}</pre>}
      </section>
      {item.location === "library" && <DepartmentsPicker name={item.name} grants={snapshot.grants ?? {}}
        setGrant={(departmentId, granted) => void run(skillsApi.setGrant(departmentId, item.name, granted).then(() => ({ notice: "" })))} />}
      <section aria-label={t("knowledge.skills.canvas.availableTo")}>
        <h3>{t("knowledge.skills.canvas.availableTo")}</h3>
        {item.location === "library" && item.availability ? item.availability.map((entry) => <div key={entry.location} className="skill-finder-tree-row">
          <span className="flex-1 truncate">{entry.label}</span>
          <SkillSwitch on={entry.state === "on"} label={t("knowledge.skills.inspector.useOn", { skill: item.name, bot: entry.label })} disabled={!item.on} toggle={(on) => void run(entry.state === "unassigned"
            ? skillsApi.assign(entry.location, item.name, on) : skillsApi.setOn(item.key, on, { forLocation: entry.location }))} />
        </div>) : <p className="text-xs text-muted">{item.origin === "found" || item.origin === "builtin" ? t("knowledge.skills.inspector.noBotYet") : folder ? t("knowledge.skills.inspector.onlyBot", { bot: folder.label }) : t("knowledge.skills.inspector.onlyThisBot")}</p>}
        {item.location === "library" && !item.on && <p className="text-xs text-muted">{t("knowledge.skills.inspector.offInLibrary")}</p>}
        {targets.length > 0 && <div className="mt-2"><Select label={t("knowledge.skills.inspector.copyTo")} value={null} placeholder={t("knowledge.skills.inspector.copyToChoose")}
          onChange={(to) => void run(skillsApi.transfer([item.key], to, "copy"))} options={targets.map((entry) => ({ value: entry.location, label: entry.label }))} /></div>}
      </section>
    </div>
    <footer className="skill-finder-inspector-foot">
      {item.origin === "found" && <button type="button" className="button sm" onClick={() => void skillsApi.reveal(item.key).catch((error) => say(problemText(error), true))}>{t("knowledge.skills.menu.reveal")}</button>}
      {own && <button type="button" className="button sm" onClick={duplicate}>{t("knowledge.skills.menu.duplicate")}</button>}
      {own && <button type="button" className="button sm ms-auto" data-danger="" onClick={remove}>{t("common.remove")}</button>}
    </footer>
  </aside>;
}
