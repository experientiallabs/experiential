import { useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowUpRight, ChevronDown, ClipboardList, File, FileText, Image, Pencil, Trash2, X } from "lucide-react";
import type { AttachmentRef, QueuedMessage } from "../../../crew-chat-types.js";
import { useT } from "../locales/use-locale.js";
import { sizeLabel } from "./keys.js";
import { Button, type Rect } from "../../ui/index.js";

/** How much of the model's context the chat uses: a 16px ring beside the model chip; it opens Compact and Start fresh. */
export function ContextRing({ percent, expanded, onClick }: { percent: number; expanded: boolean; onClick(event: React.MouseEvent<HTMLButtonElement>): void }) {
  const t = useT();
  // A small pie (an outlined disc filling clockwise), never a stroke arc that reads as a loading spinner.
  const radius = 3, circumference = 2 * Math.PI * radius;
  const shown = Math.min(100, Math.max(0, percent));
  return <button type="button" className="crew-context-ring" data-context-button="" data-tone={percent >= 80 ? "warn" : undefined} aria-expanded={expanded}
    aria-label={t("chatui.composer.context", { percent })} title={t("chatui.composer.contextUsed", { percent })} onClick={onClick}>
    <svg width={16} height={16} viewBox="0 0 16 16" aria-hidden="true">
      <circle cx={8} cy={8} r={6.25} className="crew-context-track" />
      <circle cx={8} cy={8} r={radius} className="crew-context-value" strokeDasharray={`${(shown / 100) * circumference} ${circumference}`} transform="rotate(-90 8 8)" />
    </svg>
  </button>;
}

/** Staged files above the message field: a chip each, with remove. A long paste can go back into the field. */
export function AttachmentTray({ attachments, remove, unpaste }: { attachments: AttachmentRef[]; remove(ref: AttachmentRef): void; unpaste(ref: AttachmentRef): void }) {
  const t = useT();
  if (!attachments.length) return null;
  return <div className="crew-tray" aria-label={t("chatui.message.attachments", { count: attachments.length })}>
    {attachments.map((ref) => <div key={ref.id} className="crew-tray-chip" title={ref.name}>
      {ref.thumbnail ? <img src={ref.thumbnail} alt="" /> : <span className="crew-tray-icon" aria-hidden="true">
        {ref.lines !== undefined ? <ClipboardList size={15} /> : ref.mimeType.startsWith("image/") ? <Image size={15} /> : ref.mimeType.startsWith("text/") ? <FileText size={15} /> : <File size={15} />}</span>}
      <span className="min-w-0">
        <span className="block truncate text-[12px] font-medium">{ref.lines !== undefined ? t("chatui.composer.pasted") : ref.name}</span>
        <span className="block text-[12px] text-muted">{ref.lines !== undefined ? t("chatui.composer.pastedSize", { count: ref.lines, size: sizeLabel(ref.bytes) }) : sizeLabel(ref.bytes)}</span>
      </span>
      {ref.lines !== undefined && <button type="button" aria-label={t("chatui.composer.unpaste")} title={t("chatui.composer.unpaste")} onClick={() => unpaste(ref)}><Pencil size={13} /></button>}
      <button type="button" aria-label={ref.lines !== undefined ? t("chatui.composer.removePasted") : t("chatui.composer.removeNamed", { name: ref.name })} title={t("common.remove")} onClick={() => remove(ref)}><X size={13} /></button>
    </div>)}
  </div>;
}

/** What the queue list needs of a waiting message: Crew's queued messages and the classic app's follow-ups both fit. */
export type QueueRow = Pick<QueuedMessage, "id" | "text" | "attachments" | "reason" | "problem">;

/** More waiting messages than this fold to the next one and the last one sent, with Show all. */
const QUEUE_FOLD = 2;

/**
 * The conversation's waiting messages (the run scheduler's queue, or the classic app's follow-ups),
 * each one editable, removable or sent into the turn now, with why it waits when the heading does not
 * say it (a paused or capped bot, a full thread limit, a failed start with Retry). In the Crew message
 * box it is the frame's top strip; more than two fold to the next one and the one just sent (so a new
 * send is always seen landing), keeping their places in line, until Show all.
 */
export function QueueList<Row extends QueueRow>({ queue, running, edit, remove, steer, resume, reason, retry }: {
  queue: { items: Row[]; paused: boolean }; running: boolean;
  edit(id: string): void; remove(id: string): void; steer(id: string): void; resume(): void;
  reason(item: NoInfer<Row>): string | null; retry(id: string): void;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  if (!queue.items.length) return null;
  const count = queue.items.length;
  const folds = count > QUEUE_FOLD;
  const shown = (folds && !open ? [0, count - 1] : queue.items.map((_, index) => index)).map((index) => ({ item: queue.items[index]!, index }));
  return <section className="crew-queue" aria-label={t("chatui.composer.queued")}>
    <div className="crew-queue-head">
      <span className="min-w-0 flex-1 truncate">{queue.paused ? t("chatui.composer.queuedCountPaused", { count }) : t("chatui.composer.queuedCount", { count })}</span>
      {queue.paused && !running && <Button variant="ghost" size="sm" onClick={resume}>{t("chatui.composer.sendNext")}</Button>}
      {folds && <Button variant="ghost" size="sm" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? t("chatui.composer.queueShowFewer") : t("chatui.composer.queueShowAll")}<ChevronDown size={13} aria-hidden="true" data-open={open || undefined} /></Button>}
    </div>
    {/* While the turn works, what starts when it ends: the person's own next message, then the rest. */}
    {running && !queue.paused && <p className="crew-queue-next">{count > 1 ? t("chatui.composer.nextUp", { count: count - 1 }) : t("chatui.composer.nextUpOnly")}</p>}
    <ol>
      {shown.map(({ item, index }) => {
        const why = reason(item);
        return <li key={item.id} data-reason={item.reason} data-gap={folds && !open && index === count - 1 && count > 2 ? "" : undefined}>
          <span className="crew-queue-index" aria-hidden="true">{index + 1}</span>
          <span className="min-w-0 flex-1 truncate" title={item.text}>{item.text || t("chatui.composer.files", { count: item.attachments.length })}
            {why && <span className="crew-queue-why">{why}</span>}</span>
          {item.reason === "failed" && <button type="button" className="crew-queue-retry" onClick={() => retry(item.id)}>{t("queue.retry")}</button>}
          {running && <button type="button" title={t("chatui.composer.steerHint")} aria-label={t("chatui.composer.steer")} onClick={() => steer(item.id)}><ArrowUpRight size={14} /></button>}
          <button type="button" title={t("common.edit")} aria-label={t("chatui.composer.editQueued")} onClick={() => edit(item.id)}><Pencil size={13} /></button>
          <button type="button" title={t("chatui.composer.delete")} aria-label={t("chatui.composer.deleteQueued")} onClick={() => remove(item.id)}><Trash2 size={13} /></button>
        </li>;
      })}
    </ol>
  </section>;
}

/** One suggestion row of the slash or mention list. */
export interface Suggestion { id: string; label: string; hint?: string; icon?: ReactNode; tag?: string; run(): void }

/** The slash-command or mention list above the field; the field keeps focus and drives it with the arrow keys. */
export function SuggestList({ title, items, index, setIndex, empty }: { title: string; items: Suggestion[]; index: number; setIndex(index: number): void; empty?: string }) {
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => { list.current?.querySelector(`[data-index="${index}"]`)?.scrollIntoView({ block: "nearest" }); }, [index]);
  return <div ref={list} className="crew-suggest" role="listbox" aria-label={title} id="crew-suggest">
    <p className="crew-suggest-heading">{title}</p>
    {!items.length && empty && <p className="px-2 py-2 text-[13px] text-muted">{empty}</p>}
    {items.map((item, at) => <div key={item.id} role="option" id={`crew-suggest-${at}`} data-index={at} aria-selected={at === index} className="crew-suggest-row"
      onPointerMove={() => setIndex(at)} onPointerDown={(event) => { event.preventDefault(); item.run(); }}>
      {item.icon && <span className="crew-suggest-icon" aria-hidden="true">{item.icon}</span>}
      <span className="min-w-0 flex-1">
        <span className="block truncate text-[14px]">{item.label}{item.tag && <span className="crew-suggest-tag">{item.tag}</span>}</span>
        {item.hint && <span className="block truncate text-[12px] text-muted">{item.hint}</span>}
      </span>
    </div>)}
  </div>;
}

/**
 * Where a composer popover opens: above the whole message box (8px over its top edge), at the
 * trigger's x, so a menu or panel never covers the field. Outside a composer, above the trigger.
 */
export function composerAnchor(trigger: Element): Rect {
  const own = trigger.getBoundingClientRect();
  const box = (trigger.closest(".crew-composer") ?? trigger).getBoundingClientRect();
  return { left: own.left, right: own.right, top: box.top - 4, bottom: box.top - 4 };
}
