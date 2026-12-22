import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type KeyboardEvent } from "react";
import { ArrowLeft, ArrowRight, ArrowUp, LayoutGrid, List, PanelRight, Plus, RefreshCw, Search, X } from "lucide-react";
import { Button, IconButton, Menu, Segmented, Select, useToast, type Anchor } from "../../../ui/index.js";
import { MOD } from "../../../ui/Menu.js";
import { isMac } from "../../shell.js";
import { menuEntries, type SkillMenuAction } from "./menu-entries.js";
import { closeFinder, problemText, skillsApi, useFinderState, useSkillsData, type SkillItem, type Snapshot } from "./api.js";
import { FinderCanvas } from "./FinderCanvas.js";
import { FinderFolders, folderRows, type FolderRow } from "./FinderFolders.js";
import { FinderIcons } from "./FinderIcons.js";
import { FinderStatus, SKILL_DRAG, draggedKeys } from "./FinderStatus.js";
import { back as historyBack, canBack, canForward, forward as historyForward, go, here, parentOf, startHistory, trail } from "./finder-history.js";
import { FinderInspector } from "./FinderInspector.js";
import { FinderTags, tagsOf } from "./FinderTags.js";
import { hasFiles, readDrop } from "./finder-drop.js";
import { folderOf, rowsAt, titleAt, type Row, type SortKey } from "./finder-model.js";
import { useSkillDialogs } from "./useSkillDialogs.js";
import { useDepartments } from "../departments/store.js";
import { PageShell } from "../../workspace/PageShell.js";
import { useT } from "../../locales/use-locale.js";
import { titleOf } from "./SkillName.js";

const remembered = (key: string, fallback: string) => { try { return localStorage.getItem(`exp-code.skill-finder.${key}`) ?? fallback; } catch { return fallback; } };
const remember = (key: string, value: string) => { try { localStorage.setItem(`exp-code.skill-finder.${key}`, value); } catch { /* a preference only */ } };
/** Skills copied or cut with Cmd C / Cmd X, kept while the app runs. */
let clipboard: { keys: string[]; mode: "copy" | "move" } | null = null;
/** The skill the inspector shows. */
export type ActiveSkill = SkillItem & Partial<Pick<Row, "section" | "forLocation">>;

/** Every skill as one list ("all"), one department's granted library skills ("dept:<id>"), or a folder's (library, built-in, a bot, this computer). */
function rowsFor(snapshot: Snapshot | null, show: string, query: string, sort: { key: SortKey; descending: boolean }): Row[] {
  if (!snapshot) return [];
  if (show.startsWith("dept:")) {
    const granted = new Set(snapshot.grants?.[show.slice(5)] ?? []);
    return rowsAt(snapshot, "library", query, sort).filter((row) => granted.has(row.name));
  }
  return rowsAt(snapshot, show, query, sort);
}

export function SkillFinder() {
  const state = useFinderState();
  return state.open ? <FinderPage key={state.location + String(state.open)} start={state.location} /> : null;
}

/**
 * The Skill Finder in the Workspace frame: one list of skills with a "Show" filter (all, the library,
 * built-in, a department, a bot or channel, a folder on this computer), search and Add. Selecting a
 * skill opens its files and details beside the list.
 */
function FinderPage({ start }: { start: string }) {
  const t = useT();
  const toast = useToast();
  const { data: snapshot, reload } = useSkillsData(() => skillsApi.snapshot(false), []);
  const { list: departments } = useDepartments();
  // Each Show choice is a step of the history Back and Forward walk.
  const [history, setHistory] = useState(() => startHistory(start));
  const show = here(history);
  const setShow = (location: string) => setHistory((current) => go(current, location));
  const [view, setView] = useState<"list" | "icons">(() => (remembered("view", "list") === "icons" ? "icons" : "list"));
  const [scanning, setScanning] = useState(false);
  const [dragging, setDragging] = useState<string[] | null>(null);
  const [query, setQuery] = useState("");
  const [inspector, setInspector] = useState(() => remembered("inspector", "open") !== "closed");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [anchor, setAnchor] = useState<string | null>(null);
  const [sort, setSort] = useState<{ key: SortKey; descending: boolean }>({ key: "name", descending: false });
  const [menu, setMenu] = useState<{ anchor: Anchor; label: string; actions: SkillMenuAction[] } | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [dropping, setDropping] = useState(false);
  const [file, setFile] = useState("SKILL.md");
  const [cut, setCut] = useState<string[]>(clipboard?.mode === "move" ? clipboard.keys : []);
  const body = useRef<HTMLDivElement>(null);
  const search = useRef<HTMLInputElement>(null);
  // Results speak through the window's toasts; one with Undo takes it back.
  const say = (text: string, extra: { error?: boolean; undo?: boolean | (() => void) } = {}) => {
    const undo = typeof extra.undo === "function" ? extra.undo : extra.undo && snapshot?.undo !== null ? () => void act(skillsApi.undo(), false) : undefined;
    toast.push(text, undo ? { undo } : undefined);
  };
  const dialogs = useSkillDialogs((text) => say(text, { undo: true }));

  const [tag, setTag] = useState<string | null>(null);
  const shown = useMemo(() => rowsFor(snapshot, show, query, sort), [snapshot, show, query, sort]);
  const tags = useMemo(() => tagsOf(shown), [shown]);
  const rows = useMemo(() => tag && tags.includes(tag) ? shown.filter((row) => row.tags?.includes(tag)) : shown, [shown, tag, tags]);
  const folder = folderOf(snapshot, show);
  // Where New, Paste and dropped files go: the folder shown when it takes skills, else the library.
  const target = folder && !folder.readOnly ? folder.location : "library";
  const active: ActiveSkill | undefined = rows.find((row) => selected.has(row.key) && row.key === anchor) ?? rows.find((row) => selected.has(row.key));

  useEffect(() => { setSelected(new Set()); setAnchor(null); setRenaming(null); }, [show]);
  // The Finder takes the keys from the start: Cmd F searches skills and Cmd N makes one, not the chat's.
  // The body mounts once the page's frame is placed, so it takes focus as it attaches.
  // A stable ref: React calls it again only when the element changes, so a re-render never pulls focus back.
  const attachBody = useCallback((node: HTMLDivElement | null) => {
    if (node && !node.contains(document.activeElement)) node.focus();
    body.current = node;
  }, []);

  const openSkill = (key: string) => { setSelected(new Set([key])); setAnchor(key); setFile("SKILL.md"); setInspector(true); remember("inspector", "open"); };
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
    if (!removable.length) return say(t("knowledge.skills.finder.cannotRemove"), { error: true });
    dialogs.confirm(removable.length === 1 ? t("knowledge.skills.finder.removeOne", { name: removable[0]!.split("/").at(-1)! }) : t("knowledge.skills.finder.removeMany", { count: removable.length }),
      t(removable.length === 1 ? "knowledge.skills.finder.undoIt" : "knowledge.skills.finder.undoThem"), t("common.remove"),
      async () => { await act(skillsApi.remove(removable)); setSelected(new Set()); });
  }
  function copy(mode: "copy" | "move", keys = keysOf()) {
    if (!keys.length) return;
    if (mode === "move" && rows.some((row) => keys.includes(row.key) && (row.readOnly || row.section === "shared"))) return say(t("knowledge.skills.finder.cutOnlyOwn"), { error: true });
    clipboard = { keys, mode };
    setCut(mode === "move" ? keys : []);
    say(t(mode === "move" ? "knowledge.skills.finder.cut" : "knowledge.skills.finder.copied", { count: keys.length }));
  }
  async function paste(to = target) {
    if (clipboard) { const { keys, mode } = clipboard; if (mode === "move") { clipboard = null; setCut([]); } return transfer(keys, to, mode); }
    try {
      const text = await navigator.clipboard.readText();
      if (text.trim()) await dialogs.run(skillsApi.importText(to, text));
    } catch { say(t("knowledge.skills.finder.nothingToPaste"), { error: true }); }
  }
  const newSkill = (to = target) => dialogs.create(to, titleAt(snapshot, to), (keys) => { setSelected(new Set(keys)); setAnchor(keys[0] ?? null); });
  const duplicate = (key = active?.key) => { if (key && active && !active.readOnly && (active.section ?? "own") === "own") void act(skillsApi.duplicate(key)); };
  const rescan = () => {
    setScanning(true);
    void skillsApi.snapshot(true).then(reload, (error) => say(problemText(error), { error: true })).finally(() => setScanning(false));
  };
  const up = () => { const parent = parentOf(show, snapshot, departments); if (parent) setShow(parent); };
  const toggleInspector = () => setInspector((open) => { remember("inspector", open ? "closed" : "open"); return !open; });
  const chooseView = (next: "list" | "icons") => { setView(next); remember("view", next); };
  // After linking a folder the Finder shows it.
  const link = () => void act((async () => {
    const before = new Set((snapshot?.folders ?? []).map((entry) => entry.location));
    const result = await skillsApi.link();
    const added = result && (await skillsApi.snapshot(false)).folders.find((entry) => entry.linked && !before.has(entry.location));
    reload();
    if (added) setShow(added.location);
    return result;
  })());
  const writable = (location: string) => !!snapshot?.folders.some((entry) => entry.location === location && !entry.readOnly);

  // Dragging skills inside the Finder: onto a folder, a step of the path or a place in the bar below.
  // A move by default; Alt copies, and skills this folder only shows (found, built-in, from the library) always copy.
  function dragStart(event: DragEvent, row: Row) {
    const keys = selected.has(row.key) ? [...selected] : [row.key];
    if (!selected.has(row.key)) { setSelected(new Set([row.key])); setAnchor(row.key); }
    event.dataTransfer.setData(SKILL_DRAG, JSON.stringify(keys));
    event.dataTransfer.effectAllowed = "copyMove";
    setDragging(keys);
  }
  function dropSkills(to: string, event: DragEvent) {
    const keys = draggedKeys(event.dataTransfer).filter((key) => !key.startsWith(`${to}/`));
    setDragging(null);
    if (!keys.length || !writable(to)) return;
    const fixed = (snapshot?.items ?? []).some((item) => keys.includes(item.key) && (item.readOnly || item.origin === "found" || item.origin === "builtin"))
      || rows.some((row) => keys.includes(row.key) && row.section === "shared");
    transfer(keys, to, event.altKey || fixed ? "copy" : "move");
  }

  function addMenu(at: Anchor, to = target) {
    setMenu({ anchor: at, label: t("knowledge.add"), actions: [
      { id: "new", label: t("knowledge.skills.menu.new"), run: () => newSkill(to) },
      ...(clipboard ? [{ id: "paste", label: t("knowledge.skills.menu.paste"), run: () => void paste(to) }] : []),
      { id: "paste-text", label: t("knowledge.skills.menu.pasteText"), run: () => dialogs.paste(to) },
      { id: "folder", label: t("knowledge.skills.menu.importFolder"), run: () => void dialogs.run(skillsApi.importFolder(to)) },
      { id: "files", label: t("knowledge.skills.menu.importFiles"), run: () => void dialogs.run(skillsApi.importPicked(to)) },
      { id: "link", label: t("knowledge.skills.menu.link"), separated: true, run: link },
      ...(folder?.linked ? [{ id: "unlink", label: t("knowledge.skills.sidebar.unlink", { name: folder.label }), run: () => void act(skillsApi.unlink(folder.location).then((result) => { setShow("all"); return result; })) }] : []),
      { id: "rescan", label: t("knowledge.skills.finder.rescan"), run: rescan },
    ] });
  }
  const bots = (snapshot?.folders ?? []).filter((entry) => entry.group === "bots").map((entry) => entry.location);
  const namesOf = (keys: readonly string[]) => [...new Set(keys.map((key) => key.slice(key.lastIndexOf("/") + 1)))];
  function rowMenu(at: Anchor, row: Row) {
    if (!selected.has(row.key)) { setSelected(new Set([row.key])); setAnchor(row.key); }
    const keys = selected.has(row.key) ? [...selected] : [row.key];
    const own = row.section === "own" && !row.readOnly;
    const targets = (snapshot?.folders ?? []).filter((entry) => !entry.readOnly && entry.location !== row.location);
    setMenu({ anchor: at, label: t("knowledge.actions", { name: titleOf(row) }), actions: [
      { id: "open", label: t("knowledge.skills.menu.open"), shortcut: "↩", run: () => openSkill(row.key) },
      { id: "copy", label: t("knowledge.skills.menu.copy"), shortcut: `${MOD}C`, run: () => copy("copy", keys) },
      ...(own ? [{ id: "cut", label: t("knowledge.skills.menu.cut"), shortcut: `${MOD}X`, run: () => copy("move", keys) }, { id: "duplicate", label: t("knowledge.skills.menu.duplicate"), shortcut: `${MOD}D`, run: () => duplicate(row.key) },
        { id: "rename", label: t("knowledge.rename"), run: () => setRenaming(row.key) }] : []),
      ...targets.slice(0, 8).map((place, index) => ({ id: `to-${place.location}`, label: t("knowledge.skills.menu.copyTo", { folder: place.label }), separated: index === 0, run: () => transfer(keys, place.location, "copy") })),
      // One skill as a .skill archive another computer (or another bot here) can import.
      ...(keys.length === 1 && row.origin !== "builtin" ? [{ id: "export", label: t("shell2.skills.export"), run: () => void skillsApi.exportSkill(row.key).then((path) => { if (path) say(t("shell2.skills.exported", { name: titleOf(row) })); }, (error) => say(problemText(error), { error: true })) }] : []),
      // Library skills: on every bot's list at once, or off every list, as one change with one Undo.
      ...(rows.filter((entry) => keys.includes(entry.key)).every((entry) => entry.location === "library") && bots.length ? [
        { id: "assign-all", label: t("skills2.assignAll"), separated: true, run: () => void act(skillsApi.assignMany(bots, namesOf(keys), true), false) },
        { id: "unassign-all", label: t("skills2.unassignAll"), run: () => void act(skillsApi.assignMany(bots, namesOf(keys), false), false) },
      ] : []),
      // A skill found on this computer is read only here: a copy in the library can be used and edited.
      ...(row.origin === "found" ? [{ id: "add-library", label: t("knowledge.skills.inspector.addToLibrary"), run: () => transfer(keys, "library", "copy") }] : []),
      ...(row.origin !== "builtin" ? [{ id: "reveal", label: t("knowledge.skills.menu.reveal"), run: () => void skillsApi.reveal(row.key).catch((error) => say(problemText(error), { error: true })) }] : []),
      ...(own ? [{ id: "remove", label: t("common.remove"), danger: true, separated: true, shortcut: isMac ? "⌫" : "Del", run: () => remove(keys) }] : []),
    ] });
  }

  /** A place's menu in All folders: open it, paste or make a skill there, unlink a linked folder. */
  function folderMenu(at: Anchor, row: FolderRow) {
    const place = snapshot?.folders.find((entry) => entry.location === row.location);
    const takes = writable(row.location);
    setMenu({ anchor: at, label: t("knowledge.actions", { name: row.label }), actions: [
      { id: "open", label: t("knowledge.skills.menu.open"), run: () => setShow(row.location) },
      ...(takes && clipboard ? [{ id: "paste-here", label: t("mem2.finder.pasteHere"), run: () => void paste(row.location) }] : []),
      ...(takes ? [{ id: "new", label: t("knowledge.skills.menu.new"), run: () => newSkill(row.location) }] : []),
      ...(place?.linked ? [{ id: "unlink", label: t("knowledge.skills.sidebar.unlink", { name: place.label }), separated: true, run: () => void act(skillsApi.unlink(place.location)) }] : []),
    ] });
  }

  // Focus left outside the page (the button that opened it, a chat's message box behind it): while the Finder
  // is open, Cmd F and Cmd N still belong to it. Its own fields and any dialog or menu keep their keys.
  const keysOutside = useRef<(event: globalThis.KeyboardEvent) => void>(() => {});
  keysOutside.current = (event) => {
    const target = event.target as HTMLElement | null;
    const page = body.current?.closest(".crew-page");
    if (event.defaultPrevented || !(event.metaKey || event.ctrlKey) || !page || page.contains(target) || target?.closest("dialog, [role=menu], [role=dialog]")) return;
    const key = event.key.toLowerCase();
    if (key === "f") { event.preventDefault(); search.current?.focus(); }
    else if (key === "n") { event.preventDefault(); newSkill(); }
  };
  useEffect(() => {
    const listen = (event: globalThis.KeyboardEvent) => keysOutside.current(event);
    window.addEventListener("keydown", listen, true);
    return () => window.removeEventListener("keydown", listen, true);
  }, []);

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if ((event.target as HTMLElement).closest("dialog, [role=menu]")) return;
    const typing = (event.target as HTMLElement).closest("input, textarea, select");
    const mod = event.metaKey || event.ctrlKey;
    const key = event.key.toLowerCase();
    if (mod && key === "f") { event.preventDefault(); search.current?.focus(); return; }
    // Back, Forward and the enclosing folder, as in a file browser.
    if (mod && event.key === "[") { event.preventDefault(); setHistory(historyBack); return; }
    if (mod && event.key === "]") { event.preventDefault(); setHistory(historyForward); return; }
    if (mod && event.key === "ArrowUp") { event.preventDefault(); up(); return; }
    if (event.key === "Escape") {
      if (menu || renaming) return;
      // Escape clears the search, then the selection; with neither the frame closes the page.
      if (typing && query) { event.preventDefault(); setQuery(""); body.current?.focus(); } else if (selected.size) { event.preventDefault(); setSelected(new Set()); }
      return;
    }
    // The inspector's buttons and fields keep their own keys: Delete or Space there never acts on the list.
    if (typing || (event.target as HTMLElement).closest(".skill-finder-inspector")) return;
    const handled = () => event.preventDefault();
    if (mod && key === "n") { handled(); newSkill(); }
    else if (mod && key === "a") { handled(); setSelected(new Set(rows.map((row) => row.key))); }
    else if (mod && key === "c") { handled(); copy("copy"); }
    else if (mod && key === "x") { handled(); copy("move"); }
    else if (mod && key === "v") { handled(); void paste(); }
    else if (mod && key === "d") { handled(); duplicate(); }
    else if (mod && key === "z") { handled(); void act(skillsApi.undo(), false); }
    else if (event.key === " ") { handled(); toggleInspector(); }
    else if (event.key === "Delete" || event.key === "Backspace") { handled(); remove(); }
    else if (event.key === "Enter" && active) { handled(); openSkill(active.key); }
    else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      handled();
      const index = rows.findIndex((row) => row.key === (anchor ?? ""));
      const next = rows[Math.max(0, Math.min(rows.length - 1, index + (event.key === "ArrowDown" ? 1 : -1)))];
      if (next) { setSelected(new Set([next.key])); setAnchor(next.key); }
    }
  }

  async function onDrop(event: DragEvent, to = target) {
    event.preventDefault(); event.stopPropagation(); setDropping(false);
    if (!hasFiles(event.dataTransfer)) return;
    try { await dialogs.run(skillsApi.importFiles(to, await readDrop(event.dataTransfer))); } catch (error) { say(problemText(error), { error: true }); }
  }

  const folders = snapshot?.folders ?? [];
  const showOptions = [
    { value: "root", label: t("knowledge.skills.finder.allFolders") },
    { value: "all", label: t("ui.skillsAll") },
    ...folders.filter((entry) => entry.group === "library").map((entry) => ({ value: entry.location, label: entry.label })),
    ...departments.map((department) => ({ value: `dept:${department.id}`, label: department.name })),
    ...folders.filter((entry) => entry.group !== "library").map((entry) => ({ value: entry.location, label: entry.label })),
  ];
  const tools = <>
    <div className="skill-finder-nav">
      <IconButton size={24} label={t("mem2.finder.back")} icon={<ArrowLeft size={14} className="rtl:-scale-x-100" />} disabled={!canBack(history)} onClick={() => setHistory(historyBack)} />
      <IconButton size={24} label={t("mem2.finder.forward")} icon={<ArrowRight size={14} className="rtl:-scale-x-100" />} disabled={!canForward(history)} onClick={() => setHistory(historyForward)} />
      <IconButton size={24} label={t("mem2.finder.up")} icon={<ArrowUp size={14} />} disabled={!parentOf(show, snapshot, departments)} onClick={up} />
    </div>
    <label className="crew-page-search"><Search size={14} aria-hidden="true" className="shrink-0" />
      <input ref={search} type="search" placeholder={t("knowledge.skills.finder.search")} aria-label={t("knowledge.skills.finder.search")} value={query} onChange={(event) => setQuery(event.target.value)}
        onKeyDown={(event) => {
          // Escape clears the search first; the page closes only on an Escape with nothing to clear.
          if (event.key === "Escape" && query) { event.preventDefault(); event.stopPropagation(); setQuery(""); }
        }} />
      {query && <button type="button" aria-label={t("knowledge.skills.finder.clearSearch")} onClick={() => setQuery("")}><X size={13} /></button>}
    </label>
    <Select variant="chip" label={t("ui.skillsShow")} value={show} onChange={setShow} options={showOptions} />
  </>;
  const actions = <>
    <Segmented size="sm" label={t("mem2.finder.view")} value={view} onChange={chooseView} options={[
      { value: "list", label: t("mem2.finder.asList"), icon: <List size={13} /> }, { value: "icons", label: t("mem2.finder.asIcons"), icon: <LayoutGrid size={13} /> }]} />
    <IconButton size={28} label={t("knowledge.skills.finder.rescan")} aria-busy={scanning} disabled={scanning} icon={<RefreshCw size={14} className={scanning ? "animate-spin" : undefined} />} onClick={rescan} />
    <IconButton size={28} label={t("mem2.finder.inspector")} pressed={inspector} icon={<PanelRight size={14} className="rtl:-scale-x-100" />} onClick={toggleInspector} />
    <Button size="sm" variant="primary" icon={<Plus size={14} />} aria-haspopup="menu" onClick={(event) => addMenu(event.currentTarget.getBoundingClientRect())}>{t("knowledge.add")}</Button>
  </>;
  return <PageShell title={t("knowledge.skills.finder.title")} tools={tools} actions={actions} width="full" scroll={false} close={closeFinder}>
    <div className="skill-finder-main">
    <div ref={attachBody} className="skill-finder-body" tabIndex={-1} onKeyDown={onKeyDown}>
      <div className="skill-finder-canvas" data-dropping={dropping ? "" : undefined}
        onDragOver={(event) => { if (hasFiles(event.dataTransfer)) { event.preventDefault(); setDropping(true); } }}
        onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDropping(false); }}
        onDrop={(event) => void onDrop(event)}
        onContextMenu={(event) => { if (event.target === event.currentTarget || (event.target as HTMLElement).closest("[data-empty]")) { event.preventDefault(); addMenu({ x: event.clientX, y: event.clientY }); } }}
        onClick={(event) => { if (event.target === event.currentTarget) setSelected(new Set()); }}>
        {folder?.missing && <p className="skill-finder-missing" role="status">{t("skills2.folderGone", { name: folder.label })}
          <button type="button" className="skills-link" onClick={() => void act(skillsApi.unlink(folder.location).then((result) => { setShow("all"); return result; }))}>{t("knowledge.skills.sidebar.unlink", { name: folder.label })}</button></p>}
        {show !== "root" && <FinderTags tags={tags} tag={tag} choose={setTag} />}
        {show === "root" && !query.trim() && snapshot ? <FinderFolders rows={folderRows(snapshot, departments)} open={setShow} writable={writable} drop={dropSkills} menu={folderMenu} />
          : view === "icons" && snapshot && rows.length ? <FinderIcons rows={rows} selected={selected} anchor={anchor} cut={cut} open={openSkill} menu={rowMenu}
            select={(keys, key) => { setSelected(keys); setAnchor(key); if (keys.size === 1 && !inspector) { setInspector(true); remember("inspector", "open"); } }}
            dragStart={dragStart} dragEnd={() => setDragging(null)} />
          : <FinderCanvas snapshot={snapshot} location={show} rows={rows} query={query} selected={selected} anchor={anchor} cut={cut} sort={sort}
          renaming={renaming} setSort={setSort} open={openSkill}
          select={(keys, key) => {
            setSelected(keys); setAnchor(key);
            // A click on one skill shows it again after Close preview.
            if (keys.size === 1 && !inspector) { setInspector(true); remember("inspector", "open"); }
          }}
          rename={(key, name) => { setRenaming(null); const sha = rows.find((row) => row.key === key)?.sha; if (name && name !== key.split("/").at(-1)) void act(skillsApi.rename(key, name, sha)); }}
          cancelRename={() => setRenaming(null)}
          toggle={(row, on) => {
            if (on && !row.reviewed && !row.forLocation) return void dialogs.view(row, true);
            void act(skillsApi.setOn(row.key, on, row.forLocation ? { forLocation: row.forLocation } : {}), false);
          }}
          openFile={(_row, path) => { setFile(path); setInspector(true); }}
          menu={rowMenu} dragStart={dragStart} dragEnd={() => setDragging(null)} />}
        {dropping && <div className="skill-finder-drop" aria-hidden="true">{t("mem2.finder.dropHere")}</div>}
      </div>
      {inspector && active && snapshot && <FinderInspector key={active.key} item={active} file={file} setFile={setFile} snapshot={snapshot} close={() => { setInspector(false); remember("inspector", "closed"); }}
        say={(text, error) => say(text, error ? { error: true } : { undo: true })} dialogs={dialogs} remove={() => remove([active.key])} duplicate={() => duplicate(active.key)} />}
    </div>
    <FinderStatus crumbs={trail(show, snapshot, departments)} items={show === "root" && !query.trim() ? folders.length + departments.length : rows.length} selected={selected.size} dragging={!!dragging}
      targets={folders.filter((entry) => !entry.readOnly && entry.location !== show).map((entry) => ({ location: entry.location, label: entry.label }))}
      writable={writable} open={setShow} drop={dropSkills} />
    </div>
    {menu && <Menu label={menu.label} anchor={menu.anchor} entries={menuEntries(menu.actions)} close={() => setMenu(null)} />}
    {dialogs.dialog}
  </PageShell>;
}
