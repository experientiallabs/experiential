import { useCallback, useRef, useState, type DragEvent, type MouseEvent, type ReactNode } from "react";
import { ChevronRight, File, Folder, FolderPlus, MoreHorizontal, Upload } from "lucide-react";
import type { FilesApi, FilesEntry, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import { EmptyState, IconButton, Menu, rectOf, type Anchor, type MenuEntry } from "../../../ui/index.js";
import { crewFeature } from "../../view.js";
import { baseName, formatSize, notSharedHint, rowMeta } from "./format.js";
import { t as translate, useT } from "../../locales/use-locale.js";

const api = crewFeature<FilesApi>("files");
const UPLOAD_LIMIT = 100 * 1024 * 1024;
const GROUP_SIZE = 20;

export interface ListGroup { root: FilesRootKey; label: string | null; files: FilesEntry[] }

function Row({ file, label, selected, open, menu }: { file: FilesEntry; label: string; selected: boolean; open: () => void; menu?: (event: MouseEvent) => void }) {
  return <div className="files-row-wrap" onContextMenu={menu}>
    <button type="button" className="files-row" aria-current={selected ? "true" : undefined} title={file.path} onClick={open}>
      <span className="files-row-name"><File size={14} aria-hidden="true" className="files-row-icon" /><span className="truncate">{label}</span></span>
      <span className="files-row-meta" title={file.shared === false ? notSharedHint() : undefined}>{rowMeta(file)}</span>
      <span className="files-row-size">{formatSize(file.size)}</span>
    </button>
    {menu && <IconButton className="files-row-more" size={24} label={translate("knowledge.actions", { name: label })} aria-haspopup="menu" icon={<MoreHorizontal size={14} />} onClick={menu} />}
  </div>;
}

/** A name field in place of a row: Enter saves, Escape cancels. */
function NameField({ initial, label, save, cancel }: { initial: string; label: string; save: (name: string) => Promise<void>; cancel: () => void }) {
  const [value, setValue] = useState(initial);
  const [problem, setProblem] = useState<string | null>(null);
  const submit = async () => {
    try { await save(value); } catch (error) { setProblem((error as Error).message); }
  };
  return <div className="files-name-field">
    <input aria-label={label} autoFocus value={value} onChange={(event) => setValue(event.target.value)}
      onFocus={(event) => { const dot = initial.lastIndexOf("."); event.target.setSelectionRange(0, dot > 0 ? dot : initial.length); }}
      onKeyDown={(event) => {
        if (event.key === "Enter") { event.preventDefault(); void submit(); }
        else if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); cancel(); }
      }} onBlur={() => { if (!problem) cancel(); }} />
    {problem && <p role="alert" className="files-problem">{problem}</p>}
  </div>;
}

/** A bot's or channel's files, in groups, newest first: 20 per group, then "Show all". */
export function GroupedList({ groups, selected, open, empty }: { groups: ListGroup[]; selected: { root: FilesRootKey; path: string | null }; open: (root: FilesRootKey, path: string) => void; empty: string }) {
  const t = useT();
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  if (!groups.some((group) => group.files.length)) return <div className="files-empty"><EmptyState>{empty}</EmptyState></div>;
  return <>{groups.filter((group) => group.files.length).map((group) => {
    const all = expanded.has(group.root);
    return <section key={group.root} className="files-group" aria-label={group.label ?? t("knowledge.files.files")}>
      {group.label && <h4>{group.label}</h4>}
      {(all ? group.files : group.files.slice(0, GROUP_SIZE)).map((file) => <Row key={file.path} file={file} label={file.path}
        selected={selected.root === group.root && selected.path === file.path} open={() => open(group.root, file.path)} />)}
      {!all && group.files.length > GROUP_SIZE && <button type="button" className="files-more" onClick={() => setExpanded(new Set(expanded).add(group.root))}>
        {t("knowledge.showAll", { count: group.files.length })}</button>}
    </section>;
  })}</>;
}

/** The team folder: one level at a time, with Upload (button or drop), New folder, Rename, Delete and Save a copy. */
export function TeamList({ files, folders, folder, selected, goFolder, open, report, changed, scope, emptyText, limit }: {
  files: FilesEntry[]; folders: string[]; folder: string; selected: string | null;
  /** The team folder's room in bytes, for the usage line. */
  limit?: number;
  /** The Files scope selector, at the start of the toolbar. */
  scope?: ReactNode;
  /** What an empty folder says instead of the usual line (a department's folder). */
  emptyText?: string;
  goFolder: (folder: string) => void; open: (path: string) => void; report: (problem: string) => void; changed: () => void;
}) {
  const t = useT();
  const [menu, setMenu] = useState<{ path: string; folder: boolean; at: Anchor } | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [making, setMaking] = useState(false);
  const [dropping, setDropping] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const closeMenu = useCallback(() => setMenu(null), []);
  const parentOf = (path: string) => path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
  const here = files.filter((file) => parentOf(file.path) === folder);
  const subfolders = folders.filter((path) => parentOf(path) === folder).sort((a, b) => a.localeCompare(b));
  const crumbs = folder ? folder.split("/") : [];

  async function upload(items: File[]) {
    for (const file of items) {
      if (file.size > UPLOAD_LIMIT) { report(t("knowledge.files.tooLarge", { name: file.name })); continue; }
      setStatus(t("knowledge.files.uploading", { name: file.name }));
      try { await api.uploadBytes(folder, file.name, new Uint8Array(await file.arrayBuffer())); }
      catch (error) { report(`${file.name}: ${(error as Error).message}`); }
    }
    setStatus(null); changed();
  }
  const run = (action: () => Promise<unknown>) => void action().then(changed, (error: Error) => report(error.message));
  const menuFor = (path: string, isFolder: boolean) => (event: MouseEvent) => {
    event.preventDefault();
    setMenu({ path, folder: isFolder, at: event.type === "contextmenu" && event.clientX ? { x: event.clientX, y: event.clientY } : rectOf(event.currentTarget as Element) });
  };
  const actions = (path: string, isFolder: boolean): MenuEntry[] => [
    ...(isFolder ? [] : [{ id: "download", label: t("knowledge.files.saveCopy"), run: () => run(async () => { const saved = await api.download("team", path); if (saved) setStatus(t("knowledge.files.savedTo", { path: saved })); }) },
      { id: "reveal", label: t("knowledge.files.reveal"), run: () => run(() => api.reveal("team", path)) }]),
    { id: "rename", label: t("knowledge.rename"), run: () => setRenaming(path) },
    { kind: "separator", id: "delete-separator" },
    { id: "delete", label: t("knowledge.delete"), danger: true, run: () => run(() => api.remove(path)) },
  ];
  const isFiles = (event: DragEvent) => event.dataTransfer.types.includes("Files");

  return <div ref={list} className="files-team" data-dropping={dropping ? "" : undefined}
    onDragOver={(event) => { if (!isFiles(event)) return; event.preventDefault(); event.dataTransfer.dropEffect = "copy"; setDropping(true); }}
    onDragLeave={(event) => { if (!list.current?.contains(event.relatedTarget as Node | null)) setDropping(false); }}
    onDrop={(event) => { if (!isFiles(event)) return; event.preventDefault(); setDropping(false); void upload([...event.dataTransfer.files]); }}>
    <div className="files-toolbar">
      {scope}
      <nav aria-label={t("knowledge.files.folderPath")} className="files-crumbs">
        <button type="button" onClick={() => goFolder("")} aria-current={folder ? undefined : "page"}>{t("knowledge.files.team")}</button>
        {crumbs.map((part, index) => <span key={index} className="contents"><ChevronRight size={12} aria-hidden="true" />
          <button type="button" onClick={() => goFolder(crumbs.slice(0, index + 1).join("/"))} aria-current={index === crumbs.length - 1 ? "page" : undefined}>{part}</button></span>)}
      </nav>
      {/* Icon-only at every width, so opening a preview never swaps labels for icons (S12). */}
      <IconButton size={28} label={t("knowledge.files.newFolder")} title={t("knowledge.files.newFolder")} icon={<FolderPlus size={16} />} onClick={() => setMaking(true)} />
      <IconButton size={28} label={t("knowledge.files.upload")} title={t("knowledge.files.uploadHint")} icon={<Upload size={16} />} onClick={() => run(() => api.upload(folder))} />
    </div>
    {limit !== undefined && <p className="files-meta files-usage">{t("files.teamUsed", { used: formatSize(files.reduce((sum, file) => sum + file.size, 0)), limit: formatSize(limit) })}</p>}
    {(status || dropping) && <p className="files-status" role="status">{status ?? t("knowledge.files.dropToUpload")}</p>}
    <div className="files-list-body">
      {making && <NameField initial="" label={t("knowledge.files.newFolderName")} cancel={() => setMaking(false)} save={async (name) => { await api.makeFolder(folder, name); setMaking(false); changed(); }} />}
      {subfolders.map((path) => renaming === path
        ? <NameField key={path} initial={baseName(path)} label={t("knowledge.files.newName")} cancel={() => setRenaming(null)} save={async (name) => { await api.rename(path, name); setRenaming(null); changed(); }} />
        : <div key={path} className="files-row-wrap" onContextMenu={menuFor(path, true)}>
          <button type="button" className="files-row" onClick={() => goFolder(path)}>
            <span className="files-row-name"><Folder size={14} aria-hidden="true" className="files-row-icon" /><span className="truncate">{baseName(path)}</span></span>
            <span className="files-row-meta">{t("knowledge.files.folder")}</span><span className="files-row-size" />
          </button>
          <IconButton className="files-row-more" size={24} label={t("knowledge.actions", { name: baseName(path) })} aria-haspopup="menu" icon={<MoreHorizontal size={14} />} onClick={menuFor(path, true)} />
        </div>)}
      {here.map((file) => renaming === file.path
        ? <NameField key={file.path} initial={baseName(file.path)} label={t("knowledge.files.newName")} cancel={() => setRenaming(null)} save={async (name) => { await api.rename(file.path, name); setRenaming(null); changed(); }} />
        : <Row key={file.path} file={file} label={baseName(file.path)} selected={selected === file.path} open={() => open(file.path)} menu={menuFor(file.path, false)} />)}
      {!here.length && !subfolders.length && !making && <div className="files-empty"><EmptyState>{emptyText ?? t(folder ? "knowledge.files.folderEmpty" : "knowledge.files.teamEmpty")}</EmptyState></div>}
    </div>
    {menu && <Menu label={t("knowledge.actions", { name: baseName(menu.path) })} anchor={menu.at} align="end" entries={actions(menu.path, menu.folder)} close={closeMenu} />}
  </div>;
}
