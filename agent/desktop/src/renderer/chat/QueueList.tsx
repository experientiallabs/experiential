import { useState } from "react";
import { ArrowUpRight, ChevronDown, Pencil, Trash2 } from "lucide-react";
import type { FollowUp } from "../../shared.js";
import { Button } from "../ui/index.js";
import { t } from "../locale/use-locale.js";

/** More waiting messages than this fold to the next one, with Show all. */
const QUEUE_FOLD = 2;

/**
 * The conversation's follow-ups, each one editable, removable or sent into the turn now, with why it
 * waits when the heading does not say it (a failed start with Retry). It is the message box's top
 * strip; more than two fold to the next one until Show all.
 */
export function QueueList({ items, paused, running, edit, remove, steer, resume, retry }: {
  items: FollowUp[]; paused: boolean; running: boolean;
  edit(id: string): void; remove(id: string): void; steer(id: string): void; resume(): void; retry(id: string): void;
}) {
  const [open, setOpen] = useState(false);
  if (!items.length) return null;
  const count = items.length;
  const folds = count > QUEUE_FOLD;
  const shown = folds && !open ? items.slice(0, 1) : items;
  return <section className="chat-queue" aria-label={t("chatui.composer.queued")}>
    <div className="chat-queue-head">
      <span className="min-w-0 flex-1 truncate">{paused ? t("chatui.composer.queuedCountPaused", { count }) : t("chatui.composer.queuedCount", { count })}</span>
      {paused && !running && <Button variant="ghost" size="sm" onClick={resume}>{t("chatui.composer.sendNext")}</Button>}
      {folds && <Button variant="ghost" size="sm" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? t("chatui.composer.queueShowFewer") : t("chatui.composer.queueShowAll")}<ChevronDown size={13} aria-hidden="true" data-open={open || undefined} /></Button>}
    </div>
    <ol>
      {shown.map((item, index) => {
        const why = item.reason === "failed" ? t("queue.failed", { problem: item.problem?.trim() || "?" }) : null;
        return <li key={item.id} data-reason={item.reason}>
          <span className="chat-queue-index" aria-hidden="true">{index + 1}</span>
          <span className="min-w-0 flex-1 truncate" title={item.text}>{item.text}
            {why && <span className="chat-queue-why">{why}</span>}</span>
          {item.reason === "failed" && <button type="button" className="chat-queue-retry" onClick={() => retry(item.id)}>{t("queue.retry")}</button>}
          {running && <button type="button" title={t("chatui.composer.steerHint")} aria-label={t("chatui.composer.steer")} onClick={() => steer(item.id)}><ArrowUpRight size={14} /></button>}
          <button type="button" title={t("common.edit")} aria-label={t("chatui.composer.editQueued")} onClick={() => edit(item.id)}><Pencil size={13} /></button>
          <button type="button" title={t("chatui.composer.delete")} aria-label={t("chatui.composer.deleteQueued")} onClick={() => remove(item.id)}><Trash2 size={13} /></button>
        </li>;
      })}
    </ol>
  </section>;
}
