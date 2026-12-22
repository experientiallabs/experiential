import { useCallback, useEffect, useLayoutEffect, useRef, useState, type MouseEvent, type RefObject } from "react";
import { ExternalLink, FolderOpen, MessageSquarePlus, MoreHorizontal, X } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import type { FilesApi, FilesChanges, FilesEntry, FilesPreview, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import { Button, IconButton, Menu, rectOf, type MenuEntry, type Rect } from "../../../ui/index.js";
import { crewFeature } from "../../view.js";
import { Comments, type CommentTarget } from "./Comments.js";
import { actorName, baseName, changedLine, formatSize, formatWhen } from "./format.js";
import { ChangesViewer, Viewer, ViewerBoundary } from "./viewers.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<FilesApi>("files");
type BoardCardSummary = { id: string; title: string; status: string };

/** The line a selection inside the line-numbered viewer starts on. */
function selectedLine(container: HTMLElement | null): number | null {
  const node = window.getSelection()?.anchorNode;
  if (!node || !container?.contains(node)) return null;
  const row = (node instanceof Element ? node : node.parentElement)?.closest("tr[data-line]");
  return row ? Number(row.getAttribute("data-line")) : null;
}

/** Whether an element is narrower than `width`, kept current as it resizes. */
function useNarrow(element: RefObject<HTMLElement | null>, width: number): boolean {
  const [narrow, setNarrow] = useState(false);
  useLayoutEffect(() => {
    const node = element.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => setNarrow(node.getBoundingClientRect().width < width));
    observer.observe(node);
    return () => observer.disconnect();
  }, [width]);
  return narrow;
}

/** A file beside the list: its viewer, its latest changes, actions and comments. */
export function PreviewPane({ root, path, entry, target, chatKey, close, report }: {
  root: FilesRootKey; path: string; entry: FilesEntry | undefined; target: CommentTarget | null;
  chatKey: (chat: CrewChat) => string; close: () => void; report: (problem: string) => void;
}) {
  const t = useT();
  const [preview, setPreview] = useState<FilesPreview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [wrap, setWrap] = useState(false);
  const [formatted, setFormatted] = useState(true);
  const [sheet, setSheet] = useState(0);
  const [showChanges, setShowChanges] = useState(false);
  const [showOriginal, setShowOriginal] = useState(false);
  const [original, setOriginal] = useState<{ before: string; after: string } | null | undefined>(undefined);
  const [changes, setChanges] = useState<FilesChanges | null | undefined>(undefined);
  const [composer, setComposer] = useState<{ line: number | null } | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [menu, setMenu] = useState<{ at: Rect; cards?: BoardCardSummary[] } | null>(null);
  const body = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLElement>(null);
  const menuAt = useRef<Rect>({ left: 0, top: 0, right: 0, bottom: 0 });
  // A narrow pane folds Show in folder and Open into the More menu, so the name and size keep their room.
  const narrow = useNarrow(head, 380);
  const shortcut = /Mac/.test(navigator.platform) ? "⌘⇧C" : "Ctrl+Shift+C";
  const stamp = entry ? `${entry.modified}:${entry.size}` : "";
  const hasChanges = entry?.last?.changes === true;
  useEffect(() => {
    let current = true;
    setProblem(null);
    void api.preview(root, path, sheet).then((read) => { if (current) setPreview(read); }, (error: Error) => { if (current) { setPreview(null); setProblem(error.message); } });
    return () => { current = false; };
  }, [root, path, stamp, sheet]);
  useEffect(() => {
    if (!showChanges) return;
    let current = true;
    setChanges(undefined);
    void api.changes(root, path).then((read) => { if (current) setChanges(read); }, (error: Error) => { if (current) { setChanges(null); report(error.message); } });
    return () => { current = false; };
  }, [root, path, stamp, showChanges]);
  useEffect(() => {
    if (!showOriginal) return;
    let current = true;
    setOriginal(undefined);
    void api.original(root, path).then((read) => { if (current) setOriginal(read); }, (error: Error) => { if (current) { setOriginal(null); report(error.message); } });
    return () => { current = false; };
  }, [root, path, stamp, showOriginal]);
  const closeMenu = useCallback(() => setMenu(null), []);

  const act = (action: () => Promise<unknown>) => void action().catch((error: Error) => report(error.message));
  const comment = (line: number | null) => { setShowChanges(false); setShowOriginal(false); setComposer({ line }); };
  const comparing = showChanges || showOriginal;
  const textual = !comparing && preview && (preview.kind === "code" || preview.kind === "text" || preview.kind === "html" || (preview.kind === "markdown" && !formatted));
  const at = (event: MouseEvent<HTMLButtonElement>) => rectOf(event.currentTarget);
  const more: MenuEntry[] = [
    ...(narrow ? [
      { id: "reveal", label: t("knowledge.files.reveal"), run: () => act(() => api.reveal(root, path)) },
      { id: "open", label: t("knowledge.files.openInApp"), run: () => act(() => api.open(root, path)) },
      { kind: "separator" as const, id: "open-separator" },
    ] : []),
    { id: "copy", label: t("knowledge.files.copyPath"), run: () => act(async () => { await window.desktop.copyText(await api.fullPath(root, path)); setNotice(t("knowledge.files.pathCopied")); }) },
    { id: "save", label: t("knowledge.files.saveCopy"), run: () => act(async () => { const saved = await api.download(root, path); if (saved) setNotice(t("knowledge.files.savedTo", { path: saved })); }) },
    ...(root === "team" ? [{ kind: "separator" as const, id: "attach-separator" }, { id: "attach", label: t("knowledge.files.attach"), run: () => act(async () => {
      const board = await window.desktop.crew.invoke("board", "list") as { cards: BoardCardSummary[] };
      const cards = board.cards.filter((card) => card.status !== "done");
      if (!cards.length) { setNotice(t("knowledge.files.noCards")); return; }
      setMenu({ at: menuAt.current, cards });
    }) }] : []),
  ];
  const attach = (card: BoardCardSummary) => act(async () => {
    const text = entry ? t("knowledge.files.boardCommentVersion", { path, date: new Date(entry.modified).toLocaleString() }) : t("knowledge.files.boardComment", { path });
    await window.desktop.crew.invoke("board", "comment", card.id, text);
    setNotice(t("knowledge.files.attached", { title: card.title }));
  });

  return <section className="files-preview" aria-label={t("knowledge.files.previewOf", { name: baseName(path) })}
    onKeyDown={(event) => {
      if (event.key.toLowerCase() === "c" && event.shiftKey && (event.metaKey || event.ctrlKey)) { event.preventDefault(); comment(selectedLine(body.current)); }
    }}>
    <header ref={head} className="files-preview-head">
      <div className="min-w-0 flex-1">
        <h3 title={path}>{baseName(path)}</h3>
        <p className="files-meta truncate">{[path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : null, entry ? changedLine(entry) : null, preview ? formatSize(preview.size) : null].filter(Boolean).join(" · ")}</p>
      </div>
      <IconButton label={t("knowledge.files.comment")} title={t("knowledge.files.commentShortcut", { shortcut })} icon={<MessageSquarePlus size={16} />} onClick={() => comment(null)} />
      {!narrow && <IconButton label={t("knowledge.files.reveal")} title={t("knowledge.files.reveal")} icon={<FolderOpen size={16} />} onClick={() => act(() => api.reveal(root, path))} />}
      {!narrow && <IconButton label={t("knowledge.files.open")} title={t("knowledge.files.openInApp")} icon={<ExternalLink size={16} />} onClick={() => act(() => api.open(root, path))} />}
      <IconButton label={t("knowledge.files.moreActions")} aria-haspopup="menu" title={t("knowledge.files.more")} icon={<MoreHorizontal size={16} />} onClick={(event) => { menuAt.current = at(event); setMenu({ at: menuAt.current }); }} />
      <IconButton label={t("knowledge.files.closePreview")} title={t("knowledge.files.closePreview")} icon={<X size={16} />} onClick={close} />
    </header>
    {menu && <Menu label={t(menu.cards ? "knowledge.files.boardCards" : "knowledge.files.fileActions")} anchor={menu.at} align="end" close={closeMenu}
      entries={menu.cards ? menu.cards.map((card) => ({ id: card.id, label: card.title, run: () => attach(card) })) : more} />}
    {notice && <p role="status" className="files-status">{notice}</p>}
    {(hasChanges || entry?.original || preview?.kind === "markdown" || textual) && <div className="files-view-toggles">
      {hasChanges && <button type="button" aria-pressed={showChanges} onClick={() => { setShowOriginal(false); setShowChanges(!showChanges); }}>{t(showChanges ? "knowledge.files.viewFile" : "knowledge.files.viewChanges")}</button>}
      {entry?.original && <button type="button" aria-pressed={showOriginal} onClick={() => { setShowChanges(false); setShowOriginal(!showOriginal); }}>{t(showOriginal ? "knowledge.files.viewFile" : "files.compareSent")}</button>}
      {!comparing && preview?.kind === "markdown" && <button type="button" aria-pressed={formatted} onClick={() => setFormatted(!formatted)}>{t(formatted ? "knowledge.files.viewSource" : "knowledge.files.viewFormatted")}</button>}
      {textual && preview.kind !== "text" && <button type="button" aria-pressed={wrap} onClick={() => setWrap(!wrap)}>{t(wrap ? "knowledge.files.noWrap" : "knowledge.files.wrap")}</button>}
      {textual && <span className="files-meta">{t("knowledge.files.clickLine")}</span>}
    </div>}
    <div ref={body} className="files-preview-body">
      {showOriginal ? (original === undefined ? <p className="files-note">{t("knowledge.files.loadingChanges")}</p>
        : original === null ? <p className="files-note">{t("files.noOriginal")}</p>
        : <section aria-label={t("files.comparedSent", { name: baseName(path) })}>
          <h4 className="files-changes-title">{t("files.comparedSentTitle")}</h4>
          <ChangesViewer before={original.before} after={original.after} />
        </section>)
        : showChanges ? (changes === undefined ? <p className="files-note">{t("knowledge.files.loadingChanges")}</p>
        : changes === null ? <p className="files-note">{t("knowledge.files.noEarlier")}</p>
        : <section aria-label={t("knowledge.files.whatChangedIn", { name: baseName(path) })}>
          <h4 className="files-changes-title">{t("knowledge.files.whatChanged", { who: actorName(changes.by), when: formatWhen(changes.at) })}</h4>
          <ChangesViewer before={changes.before} after={changes.after} />
        </section>)
        : problem ? <p role="alert" className="files-note">{problem}</p>
        : !preview ? <p className="files-note">{t("knowledge.files.loadingPreview")}</p>
        : <ViewerBoundary resetKey={`${root}/${path}`}><Viewer preview={preview} wrap={wrap} formatted={formatted} commentLine={(line) => comment(line)} selectSheet={setSheet} /></ViewerBoundary>}
      {!comparing && preview?.kind === "none" && <div className="files-actions files-actions-start">
        <Button size="sm" onClick={() => act(() => api.open(root, path))}>{t("knowledge.files.open")}</Button>
        <Button size="sm" onClick={() => act(() => api.reveal(root, path))}>{t("knowledge.files.reveal")}</Button>
      </div>}
    </div>
    <Comments root={root} path={path} composing={composer !== null} line={composer?.line ?? null} closeComposer={() => setComposer(null)}
      target={target} chatKey={chatKey} report={report} />
  </section>;
}
