import { useEffect, useMemo, useRef, useState, type DragEvent, type KeyboardEvent } from "react";
import { ArrowLeft, ArrowUp, ChevronLeft, ChevronRight, LayoutGrid, List, PanelRight, Plus, RotateCw, Search, X } from "lucide-react";
import { ChatMenu, type MenuAction } from "../../ChatMenu.js";
import { closeFinder, problemText, skillsApi, useFinderState, useSkillsData, type SkillItem } from "./api.js";
import { FinderCanvas } from "./FinderCanvas.js";
import { FinderInspector } from "./FinderInspector.js";
import { FinderSidebar } from "./FinderSidebar.js";
import { hasFiles, hasSkills, readDrop, SKILL_DRAG } from "./finder-drop.js";
import { crumbs, folderOf, isSkillLocation, parentOf, rowsAt, skillKeyOf, titleAt, type Row, type SortKey } from "./finder-model.js";
import { useSkillDialogs } from "./useSkillDialogs.js";
import { FinderDepartments } from "./FinderDepartments.js";
import { useDepartmentMoves } from "./department-moves.js";

const remembered = (key: string, fallback: string) => { try { return localStorage.getItem(`exp-code.skill-finder.${key}`) ?? fallback; } catch { return fallback; } };
const remember = (key: string, value: string) => { try { localStorage.setItem(`exp-code.skill-finder.${key}`, value); } catch { /* a preference only */ } };
/** Skills copied or cut with Cmd C / Cmd X, kept while the app runs. */
let clipboard: { keys: string[]; mode: "copy" | "move" } | null = null;
/** The skill the inspector shows: a row, or a skill opened to its files. */
export type ActiveSkill = SkillItem & Partial<Pick<Row, "section" | "forLocation">>;
type Notice = { text: string; error?: boolean; undo?: boolean | (() => void) };

export function SkillFinder() {
  const state = useFinderState();
  return state.open ? <FinderPage key={state.location + String(state.open)} start={state.location} /> : null;
}

function FinderPage({ start }: { start: string }) {
  const { data: snapshot, reload } = useSkillsData(() => skillsApi.snapshot(false), []);
  const [history, setHistory] = useState({ stack: ["root", start].filter((entry, index, all) => all.indexOf(entry) === index), index: start === "root" ? 0 : 1 });
  const location = history.stack[history.index]!;
  const [query, setQuery] = useState("");
  const [view, setView] = useState<"list" | "icons">(() => remembered("view", "list") === "icons" ? "icons" : "list");
  const [inspector, setInspector] = useState(() => remembered("inspector", "open") !== "closed");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [anchor, setAnchor] = useState<string | null>(null);
  const [sort, setSort] = useState<{ key: SortKey; descending: boolean }>({ key: "name", descending: false });
  const [notice, setNotice] = useState<Notice | null>(null);
  const [menu, setMenu] = useState<{ at: { x: number; y: number }; label: string; actions: MenuAction[] } | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [dropping, setDropping] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [file, setFile] = useState("SKILL.md");
  const [cut, setCut] = useState<string[]>(clipboard?.mode === "move" ? clipboard.keys : []);
  const page = useRef<HTMLDivElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const say = (text: string, extra: Partial<Notice> = {}) => setNotice({ text, ...extra });
  const dialogs = useSkillDialogs((text) => say(text, { undo: true }));
  const moves = useDepartmentMoves(snapshot, (text, undo) => say(text, undo ? { undo } : { error: true }), reload);

  const rows = useMemo(() => rowsAt(snapshot, location, query, sort), [snapshot, location, query, sort]);
  const folder = folderOf(snapshot, location);
  const writable = !!folder && !folder.readOnly;
  const openSkill = isSkillLocation(location) ? snapshot?.items.find((item) => item.key === skillKeyOf(location)) : undefined;
  const active: ActiveSkill | undefined = openSkill ?? rows.find((row) => selected.has(row.key) && row.key === anchor) ?? rows.find((row) => selected.has(row.key));

  useEffect(() => { page.current?.focus(); }, []);
  useEffect(() => { setSelected(new Set()); setAnchor(null); setRenaming(null); }, [location]);

  function go(next: string) {
    if (next === location) return;
    setHistory(({ stack, index }) => ({ stack: [...stack.slice(0, index + 1), next], index: index + 1 }));
    setQuery("");
  }
  const back = () => setHistory((current) => ({ ...current, index: Math.max(0, current.index - 1) }));
  const forward = () => setHistory((current) => ({ ...current, index: Math.min(current.stack.length - 1, current.index + 1) }));
  const up = () => { const parent = parentOf(location); if (parent) go(parent); };

  async function act(work: Promise<{ notice: string; keys?: string[] } | null>, select = true) {
    try {
      const result = await work;
      if (!result) return;
      if (result.notice) say(result.notice, { undo: true });
      if (select && result.keys?.length) { setSelected(new Set(result.keys)); setAnchor(result.keys[0]!); }
    } catch (error) { say(problemText(error), { error: true }); }
  }
  const keysOf = (keys?: string[]) => keys ?? [...selected];
  function transfer(keys: string[], to: string, mode: "copy" | "move") { void act(skillsApi.transfer(keys, to, mode), false); }
  function remove(keys = keysOf()) {
    const removable = rows.filter((row) => keys.includes(row.key) && !row.readOnly && row.section === "own").map((row) => row.key);
    if (!removable.length) return say("Built-in, shared and found skills cannot be removed here.", { error: true });
    dialogs.confirm(removable.length === 1 ? `Remove ${removable[0]!.split("/").at(-1)}?` : `Remove ${removable.length} skills?`, "Cmd Z puts them back.", "Remove",
      async () => { await act(skillsApi.remove(removable)); setSelected(new Set()); });
  }
  function copy(mode: "copy" | "move", keys = keysOf()) {
    if (!keys.length) return;
    if (mode === "move" && rows.some((row) => keys.includes(row.key) && (row.readOnly || row.section === "shared"))) return say("Only a folder's own skills can be cut.", { error: true });
    clipboard = { keys, mode };
    setCut(mode === "move" ? keys : []);
    say(`${mode === "move" ? "Cut" : "Copied"} ${keys.length === 1 ? "1 skill" : `${keys.length} skills`}.`);
  }
  async function paste(to = location) {
    if (!snapshot?.folders.some((entry) => entry.location === to && !entry.readOnly)) return say("Open a bot or the library to paste.", { error: true });
    if (clipboard) { const { keys, mode } = clipboard; if (mode === "move") { clipboard = null; setCut([]); } return transfer(keys, to, mode); }
    try {
      const text = await navigator.clipboard.readText();
      if (text.trim()) await dialogs.run(skillsApi.importText(to, text));
    } catch { say("Nothing to paste.", { error: true }); }
  }
  const newSkill = (to = location) => writable || to !== location ? dialogs.create(to, titleAt(snapshot, to), (keys) => { setSelected(new Set(keys)); setAnchor(keys[0] ?? null); })
    : say("Open a bot or the library to make a skill there.", { error: true });
  const duplicate = (key = active?.key) => { if (key && active && !active.readOnly && (active.section ?? "own") === "own") void act(skillsApi.duplicate(key)); };

  function addMenu(at: { x: number; y: number }, to = location) {
    const can = !!snapshot?.folders.some((entry) => entry.location === to && !entry.readOnly);
    setMenu({ at, label: "Add", actions: [
      ...(can ? [{ id: "new", label: "New skill...", run: () => newSkill(to) },
        ...(clipboard ? [{ id: "paste", label: "Paste", run: () => void paste(to) }] : []),
        { id: "paste-text", label: "Paste SKILL.md...", run: () => dialogs.paste(to) },
        { id: "folder", label: "Import folder...", run: () => void dialogs.run(skillsApi.importFolder(to)) },
        { id: "files", label: "Import files or archives...", run: () => void dialogs.run(skillsApi.importPicked(to)) }] : []),
      { id: "link", label: "Link local folder...", separated: can, run: () => void act(skillsApi.link().then((result) => { reload(); return result; })) },
    ] });
  }
  function rowMenu(at: { x: number; y: number }, row: Row) {
    if (!selected.has(row.key)) { setSelected(new Set([row.key])); setAnchor(row.key); }
    const keys = selected.has(row.key) ? [...selected] : [row.key];
    const own = row.section === "own" && !row.readOnly;
    const targets = (snapshot?.folders ?? []).filter((entry) => !entry.readOnly && entry.location !== row.location);
    setMenu({ at, label: `${row.name} actions`, actions: [
      { id: "open", label: "Open", run: () => go(`skill:${row.key}`) },
      { id: "copy", label: "Copy", run: () => copy("copy", keys) },
      ...(own ? [{ id: "cut", label: "Cut", run: () => copy("move", keys) }, { id: "duplicate", label: "Duplicate", run: () => duplicate(row.key) },
        { id: "rename", label: "Rename", run: () => setRenaming(row.key) }] : []),
      ...targets.slice(0, 8).map((target, index) => ({ id: `to-${target.location}`, label: `Copy to ${target.label}`, separated: index === 0, run: () => transfer(keys, target.location, "copy") })),
      ...(row.origin === "found" ? [{ id: "reveal", label: "Show in folder", run: () => void skillsApi.reveal(row.key).catch((error) => say(problemText(error), { error: true })) }] : []),
      ...(own ? [{ id: "remove", label: "Remove", danger: true, separated: true, run: () => remove(keys) }] : []),
    ] });
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if ((event.target as HTMLElement).closest("dialog, [role=menu]")) return;
    const typing = (event.target as HTMLElement).closest("input, textarea, select");
    const mod = event.metaKey || event.ctrlKey;
    const key = event.key.toLowerCase();
    if (mod && key === "f") { event.preventDefault(); search.current?.focus(); return; }
    if (event.key === "Escape") {
      if (menu || renaming) return;
      event.preventDefault();
      if (typing && query) { setQuery(""); page.current?.focus(); } else if (selected.size) setSelected(new Set()); else closeFinder();
      return;
    }
    if (typing) return;
    const handled = () => event.preventDefault();
    if (mod && key === "n") { handled(); newSkill(); }
    else if (mod && event.key === "ArrowUp") { handled(); up(); }
    else if (mod && event.key === "[") { handled(); back(); }
    else if (mod && event.key === "]") { handled(); forward(); }
    else if (mod && key === "a") { handled(); setSelected(new Set(rows.map((row) => row.key))); }
    else if (mod && key === "c") { handled(); copy("copy"); }
    else if (mod && key === "x") { handled(); copy("move"); }
    else if (mod && key === "v") { handled(); void paste(); }
    else if (mod && key === "d") { handled(); duplicate(); }
    else if (mod && key === "z") { handled(); void act(skillsApi.undo(), false); }
    else if (event.key === " ") { handled(); setInspector((open) => { remember("inspector", open ? "closed" : "open"); return !open; }); }
    else if (event.key === "Delete" || event.key === "Backspace") { handled(); remove(); }
    else if (event.key === "Enter" && active && !isSkillLocation(location)) { handled(); if (!mod) go(`skill:${active.key}`); }
    else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      handled();
      const index = rows.findIndex((row) => row.key === (anchor ?? ""));
      const next = rows[Math.max(0, Math.min(rows.length - 1, index + (event.key === "ArrowDown" ? 1 : -1)))];
      if (next) { setSelected(new Set([next.key])); setAnchor(next.key); }
    }
  }

  async function onDrop(event: DragEvent, to = location) {
    event.preventDefault(); event.stopPropagation(); setDropping(false);
    if (hasSkills(event.dataTransfer)) {
      const keys = JSON.parse(event.dataTransfer.getData(SKILL_DRAG)) as string[];
      return transfer(keys, to, event.altKey ? "copy" : "move");
    }
    if (!hasFiles(event.dataTransfer)) return;
    if (!snapshot?.folders.some((entry) => entry.location === to && !entry.readOnly)) return say("Drop skills on a bot or the library.", { error: true });
    try { await dialogs.run(skillsApi.importFiles(to, await readDrop(event.dataTransfer))); } catch (error) { say(problemText(error), { error: true }); }
  }

  const count = isSkillLocation(location) ? (openSkill?.files.length ?? 0) : location === "root" && !query ? (snapshot?.folders.length ?? 0) : rows.length;
  return <div ref={page} className="skill-finder" role="dialog" aria-modal="true" aria-label="Skill Finder" tabIndex={-1} onKeyDown={onKeyDown}>
    <header className="skill-finder-toolbar">
      <button type="button" className="icon-button" aria-label="Back to chat" title="Back to chat" onClick={closeFinder}><ArrowLeft size={16} /></button>
      <span className="skill-finder-nav">
        <button type="button" className="icon-button" aria-label="Back" title="Back (Cmd [)" disabled={history.index === 0} onClick={back}><ChevronLeft size={16} /></button>
        <button type="button" className="icon-button" aria-label="Forward" title="Forward (Cmd ])" disabled={history.index >= history.stack.length - 1} onClick={forward}><ChevronRight size={16} /></button>
        <button type="button" className="icon-button" aria-label="Enclosing folder" title="Enclosing folder (Cmd Up)" disabled={!parentOf(location)} onClick={up}><ArrowUp size={16} /></button>
      </span>
      <select className="skill-finder-location" aria-label="Location" value={isSkillLocation(location) ? folder?.location ?? "root" : location} onChange={(event) => go(event.target.value)}>
        <option value="root">All folders</option>
        {snapshot?.folders.map((entry) => <option key={entry.location} value={entry.location}>{entry.label}</option>)}
      </select>
      <h1 className="skill-finder-title">{titleAt(snapshot, location)}</h1>
      <span className="skill-finder-segment" role="group" aria-label="View">
        <button type="button" aria-label="List view" aria-pressed={view === "list"} onClick={() => { setView("list"); remember("view", "list"); }}><List size={15} /></button>
        <button type="button" aria-label="Icon view" aria-pressed={view === "icons"} onClick={() => { setView("icons"); remember("view", "icons"); }}><LayoutGrid size={15} /></button>
      </span>
      <button type="button" className="icon-button" aria-label="Toggle preview" aria-pressed={inspector} title="Toggle preview (Space)" onClick={() => setInspector((open) => { remember("inspector", open ? "closed" : "open"); return !open; })}><PanelRight size={16} /></button>
      <button type="button" className="icon-button" aria-label="Rescan skills" title="Rescan skills" data-spinning={scanning ? "" : undefined}
        onClick={() => { setScanning(true); void skillsApi.snapshot(true).then(reload, (error) => say(problemText(error), { error: true })).finally(() => setScanning(false)); }}><RotateCw size={15} /></button>
      <button type="button" className="button" aria-haspopup="menu" onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); addMenu({ x: box.left, y: box.bottom + 4 }); }}><Plus size={13} />Add</button>
      <label className="skill-finder-search"><Search size={14} aria-hidden="true" />
        <input ref={search} type="search" placeholder="Search skills" aria-label="Search skills" value={query} onChange={(event) => setQuery(event.target.value)} />
        {query && <button type="button" aria-label="Clear search" onClick={() => setQuery("")}><X size={13} /></button>}
      </label>
    </header>
    <div className="skill-finder-body">
      <FinderSidebar folders={snapshot?.folders ?? []} location={folder?.location ?? location} go={go} drop={(event, to) => void onDrop(event, to)}
        unlink={(at) => void act(skillsApi.unlink(at).then((result) => { if (location === at) go("root"); return result; }))}
        link={() => void act(skillsApi.link())}
        departments={<FinderDepartments snapshot={snapshot} folders={snapshot?.folders ?? []} location={folder?.location ?? location} go={go}
          grantSkills={moves.grantSkills} moveBot={moves.moveBot} />} />
      <main className="skill-finder-canvas" data-dropping={dropping ? "" : undefined}
        onDragOver={(event) => { if (hasFiles(event.dataTransfer) || hasSkills(event.dataTransfer)) { event.preventDefault(); if (hasFiles(event.dataTransfer)) setDropping(true); } }}
        onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDropping(false); }}
        onDrop={(event) => void onDrop(event)}
        onContextMenu={(event) => { if (event.target === event.currentTarget || (event.target as HTMLElement).dataset.empty !== undefined) { event.preventDefault(); addMenu({ x: event.clientX, y: event.clientY }); } }}
        onClick={(event) => { if (event.target === event.currentTarget) setSelected(new Set()); }}>
        <FinderCanvas snapshot={snapshot} location={location} rows={rows} view={view} query={query} selected={selected} anchor={anchor} cut={cut} sort={sort} writable={writable}
          renaming={renaming} setSort={setSort} go={go}
          select={(keys, key) => { setSelected(keys); setAnchor(key); }}
          rename={(key, name) => { setRenaming(null); const sha = rows.find((row) => row.key === key)?.sha; if (name && name !== key.split("/").at(-1)) void act(skillsApi.rename(key, name, sha)); }}
          cancelRename={() => setRenaming(null)}
          toggle={(row, on) => {
            if (on && !row.reviewed && !row.forLocation) return void dialogs.view(row, true);
            void act(skillsApi.setOn(row.key, on, row.forLocation ? { forLocation: row.forLocation } : {}), false);
          }}
          openFile={(_row, path) => { setFile(path); setInspector(true); }}
          menu={rowMenu} dropOn={(event, to) => void onDrop(event, to)} />
        {dropping && <div className="skill-finder-drop" aria-hidden="true">{isSkillLocation(location) ? `Drop files into ${titleAt(snapshot, location)}` : "Drop to add skills here"}</div>}
      </main>
      {inspector && active && <FinderInspector key={active.key} item={active} file={file} setFile={setFile} snapshot={snapshot!} close={() => setInspector(false)}
        say={(text, error) => say(text, error ? { error: true } : { undo: true })} dialogs={dialogs} remove={() => remove([active.key])} duplicate={() => duplicate(active.key)} />}
    </div>
    <footer className="skill-finder-status">
      <nav aria-label="Path" className="skill-finder-crumbs">
        {crumbs(snapshot, location).map((crumb, index, all) => <span key={crumb.location}>
          {index > 0 && <ChevronRight size={12} aria-hidden="true" />}
          <button type="button" aria-current={index === all.length - 1 ? "page" : undefined} onClick={() => go(crumb.location)}
            onDragOver={(event) => { if (hasSkills(event.dataTransfer)) event.preventDefault(); }} onDrop={(event) => void onDrop(event, crumb.location)}>{crumb.label}</button>
        </span>)}
      </nav>
      {notice ? <span className="skill-finder-notice" data-error={notice.error ? "" : undefined} role={notice.error ? "alert" : "status"}>{notice.text}
        {(typeof notice.undo === "function" || (notice.undo && snapshot?.undo !== null)) && <button type="button" className="skills-link" onClick={() => {
          const undo = notice.undo;
          setNotice(null);
          if (typeof undo === "function") undo(); else void act(skillsApi.undo(), false);
        }}>Undo</button>}</span> : <span />}
      <span className="skill-finder-count">{selected.size > 0 ? `${selected.size} selected` : count === 1 ? "1 item" : `${count} items`}</span>
    </footer>
    {menu && <ChatMenu label={menu.label} at={menu.at} actions={menu.actions} close={() => setMenu(null)} />}
    {dialogs.dialog}
  </div>;
}
