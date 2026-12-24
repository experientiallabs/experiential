import { useEffect, useRef, type DragEvent, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import { ChevronRight, MoreHorizontal, Phone, Pin } from "lucide-react";
import { isMac, shortTime, type CrewChatStatus } from "../shell.js";
import { shortcutFor } from "../palette/shortcuts.js";
import { lastLineText, rowLabelSuffix, rowLine, rowMeta, rowTone } from "./model.js";
import { rowMarks, rowNotes } from "../slots/sidebar.js";
import { ThreadChipMark } from "../slots/ThreadChip.js";
import { t, useT } from "../locales/use-locale.js";

/** A name edited in place: Enter or leaving the field saves, Escape cancels. */
export function RenameField({ value, label, save, cancel }: { value: string; label: string; save(name: string): void; cancel(): void }) {
  const field = useRef<HTMLInputElement>(null);
  const done = useRef(false);
  useEffect(() => { field.current?.focus(); field.current?.select(); }, []);
  const finish = (keep: boolean) => {
    if (done.current) return;
    done.current = true;
    const name = field.current?.value.trim() ?? "";
    if (keep && name && name !== value) save(name); else cancel();
  };
  return <input ref={field} className="crew-sb-rename" aria-label={label} defaultValue={value} maxLength={80}
    onClick={(event) => event.stopPropagation()}
    onKeyDown={(event) => {
      // The row's own keys (Delete, arrows) stay out of the field; a window shortcut that works while
      // typing (Mod+L to the message box, Mod+K) still reaches the window, and leaving the field saves.
      if (!shortcutFor(event.nativeEvent, isMac, true)) event.stopPropagation();
      if (event.key === "Enter") { event.preventDefault(); finish(true); }
      else if (event.key === "Escape") { event.preventDefault(); finish(false); }
    }}
    onBlur={() => finish(true)} />;
}

/** Where a dragged row would land, drawn as a bar above or below this row, or `onto` it (a tint: the two group together). */
export type DropMark = "before" | "after" | "onto" | undefined;

export interface RowProps {
  /** `bot:<id>` or `channel:<id>`: finds the row again after it moves. */
  rowKey: string;
  title: string;
  fallback: string;
  /** The row's hover text (a bot's model). */
  tooltip?: string;
  avatar: ReactNode;
  status: CrewChatStatus;
  selected: boolean;
  dimmed?: boolean;
  renaming: boolean;
  rename(name: string): void;
  cancelRename(): void;
  startRename(): void;
  open(): void;
  /** Opens the row's menu at a point. */
  menu(at: { x: number; y: number }): void;
  /** Alt+Up/Down. */
  step(delta: -1 | 1): void;
  threads?: { expanded: boolean; toggle(): void };
  /** Quiet marks at the row's end: pinned, and a call in progress with it. */
  pinned?: boolean;
  onCall?: boolean;
  /** The row's accessible name instead of its title and state (a Needs you row says what it opens). */
  label?: string;
  drop: DropMark;
  drag: {
    start(event: DragEvent): void; end(): void;
    over(event: DragEvent): void; leave(event: DragEvent): void; land(event: DragEvent): void;
  };
}

export function menuAt(event: MouseEvent | KeyboardEvent, anchor: HTMLElement): { x: number; y: number } {
  if ("clientX" in event && event.type === "contextmenu" && event.clientX) return { x: event.clientX, y: event.clientY };
  const box = anchor.getBoundingClientRect();
  return { x: box.right - 8, y: box.bottom };
}

/**
 * A bot or channel row, one 36px line: avatar, name, the role or status muted after it, and for an
 * unread reply its dot (the time is the thread rows' and the Inbox's). The muted line only shows while it
 * has room beside the whole name; a long name truncates alone. It never moves for activity.
 */
export function ChatRow(props: RowProps) {
  const t = useT();
  const { title, status, selected, renaming, threads } = props;
  const wrap = useRef<HTMLDivElement>(null);
  const note = useRowNote(props.rowKey, status);
  const marks = useRowMarks(props.rowKey);
  const line = note ?? rowLine(status, props.fallback);
  const openMenu = (event: MouseEvent | KeyboardEvent) => { event.preventDefault(); props.menu(menuAt(event, wrap.current!)); };
  function keys(event: KeyboardEvent) {
    if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) openMenu(event);
    else if (event.altKey && (event.key === "ArrowUp" || event.key === "ArrowDown")) { event.preventDefault(); props.step(event.key === "ArrowUp" ? -1 : 1); }
    else if (event.key === "F2") { event.preventDefault(); props.startRename(); }
  }
  return <div ref={wrap} className="crew-row-wrap crew-sb-row relative" data-drop={props.drop} data-threads={threads ? "" : undefined}
    draggable={!renaming} onDragStart={props.drag.start} onDragEnd={props.drag.end} onDragOver={props.drag.over} onDragLeave={props.drag.leave} onDrop={props.drag.land}
    onContextMenu={openMenu}>
    <button className="crew-row" data-crew-row={props.rowKey} data-hidden={props.dimmed ? "" : undefined} aria-current={selected ? "page" : undefined}
      aria-label={props.label ?? `${title}${rowLabelSuffix(status)}`} aria-description={line === lastLineText(status) ? line : undefined} title={props.tooltip} onClick={() => { if (!renaming) props.open(); }} onKeyDown={keys}>
      {props.avatar}
      <span className="crew-row-copy">
        {renaming ? <RenameField value={title} label={t("shellui.threads.renameNamed", { name: title })} save={props.rename} cancel={props.cancelRename} /> : <strong>{title}</strong>}
        {/* A last line is drawn from an attribute so the reply's words stay the transcript's own (Find, message search, and the specs' text queries);
            screen readers hear it as the row's description. */}
        {line === lastLineText(status) ? <span className="crew-row-last" data-line={line} /> : <span data-tone={note ? "failed" : rowTone(status, line)}>{line}</span>}
      </span>
      <RowMeta status={status} selected={selected} pinned={props.pinned} onCall={props.onCall} marks={marks} />
    </button>
    <button className="crew-row-more icon-button" aria-label={t("crew.sidebar.actions", { name: title })} aria-haspopup="menu" onClick={openMenu}><MoreHorizontal size={14} /></button>
    {threads && <button className="crew-sb-chevron" aria-label={t(threads.expanded ? "shellui.row.hideThreads" : "shellui.row.showThreads", { name: title })} aria-expanded={threads.expanded}
      onClick={threads.toggle}><ChevronRight size={13} /></button>}
  </div>;
}

/** A feature's note for an idle row (`rowNotes`); row keys read "bot:<id>", "channel:<id>" or "attention:<kind>:<id>". */
function useRowNote(rowKey: string, status: CrewChatStatus): string | null {
  const parts = rowKey.split(":");
  const [kind, id] = parts[0] === "attention" ? [parts[1], parts[2]] : [parts[0], parts[1]];
  const chat = { kind: kind === "channel" ? "channel" : "bot", id: id ?? "" } as const;
  // Entries are registered once at startup, so the hooks run in the same order on every render.
  const notes = rowNotes.entries().map((entry) => entry.useNote(chat, status.last?.at ?? null));
  const busy = status.working || status.awaitingApproval || status.paused || status.queued || status.waiting > 0;
  return busy || (kind !== "bot" && kind !== "channel") ? null : notes.find((note) => note) ?? null;
}

/** Features' marks for a bot row (`rowMarks`); hooks in registration order on every row. */
function useRowMarks(rowKey: string): { label: string; node: ReactNode }[] {
  const [kind, id] = rowKey.split(":");
  const chat = { kind: "bot", id: kind === "bot" ? id ?? "" : "" } as const;
  return rowMarks.entries().map((entry) => entry.useMark(chat)).filter((mark): mark is { label: string; node: ReactNode } => !!mark);
}

/** A row's end: features' marks, its call and pin marks, then the queue behind its work or its last line's time, then the unread dot. */
function RowMeta({ status, selected, pinned, onCall, marks = [] }: { status: CrewChatStatus; selected: boolean; pinned?: boolean; onCall?: boolean; marks?: { label: string; node: ReactNode }[] }) {
  const meta = rowMeta(status);
  const unread = status.unread && !selected;
  if (!meta.text && !unread && !pinned && !onCall && !marks.length) return null;
  return <span className="crew-sb-meta">
    {marks.map((mark) => <span key={mark.label} className="crew-sb-mark" role="img" aria-label={mark.label} title={mark.label}>{mark.node}</span>)}
    {onCall && <span className="crew-sb-mark" role="img" aria-label={t("roster.row.onCall")} title={t("roster.row.onCall")}><Phone size={12} aria-hidden="true" /></span>}
    {pinned && <span className="crew-sb-mark" role="img" aria-label={t("roster.row.pinned")} title={t("roster.row.pinned")}><Pin size={12} aria-hidden="true" /></span>}
    {meta.text && <span className="crew-sb-time" data-tone={meta.queued ? "queued" : undefined}>{meta.text}</span>}
    {unread && <span className="crew-unread" aria-hidden="true" />}
  </span>;
}

/** One of a bot's conversations under its row. */
export function ThreadRow({ id, title, main, pinned = false, status, selected, renaming, rename, cancelRename, startRename, open, menu, drag }: {
  id: string; title: string; main: boolean; status: CrewChatStatus; selected: boolean; renaming: boolean;
  /** Pinned threads lead their bot's list and carry a pin mark. */
  pinned?: boolean;
  rename(name: string): void; cancelRename(): void; open(): void; menu(at: { x: number; y: number }): void;
  /** Double-click renames (the main conversation has no title of its own). */
  startRename?(): void;
  /** Dragging files the thread in a folder. */
  drag?: { start(event: DragEvent): void; end(): void };
}) {
  const t = useT();
  const wrap = useRef<HTMLDivElement>(null);
  const openMenu = (event: MouseEvent | KeyboardEvent) => { event.preventDefault(); menu(menuAt(event, wrap.current!)); };
  const mark = status.awaitingApproval ? t("shellui.row.approval") : status.working ? t("shellui.status.working") : status.waiting ? t("shellui.app.waiting", { count: status.waiting }) : shortTime(status.updatedAt);
  return <div ref={wrap} className="crew-row-wrap crew-sb-thread relative" onContextMenu={openMenu}
    draggable={!!drag && !renaming} onDragStart={drag?.start} onDragEnd={drag?.end}>
    <button className="crew-sb-thread-button" data-thread={id} aria-current={selected ? "page" : undefined} aria-label={`${main ? t("shellui.row.mainThread") : title}${pinned ? t("chatActions.pinnedSuffix") : ""}${rowLabelSuffix(status)}`}
      onClick={() => { if (!renaming) open(); }} onDoubleClick={() => { if (!renaming) startRename?.(); }}
      onKeyDown={(event) => { if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) openMenu(event); }}>
      {renaming ? <RenameField value={title} label={t("shellui.threads.renameNamed", { name: title })} save={rename} cancel={cancelRename} /> : <span className="crew-sb-thread-title" data-main={main ? "" : undefined}>{pinned && <Pin size={11} className="crew-sb-thread-pin" aria-hidden="true" />}{title}</span>}
      <ThreadChipMark conversationId={id} />
      <span className="crew-sb-time" data-tone={status.awaitingApproval ? "approval" : undefined}>{mark}</span>
      {status.unread && !selected && <span className="crew-unread" aria-hidden="true" />}
    </button>
    <button className="crew-row-more icon-button" aria-label={t("crew.sidebar.actions", { name: main ? t("shellui.row.mainThread") : title })} aria-haspopup="menu" tabIndex={-1} onClick={openMenu}><MoreHorizontal size={13} /></button>
  </div>;
}
