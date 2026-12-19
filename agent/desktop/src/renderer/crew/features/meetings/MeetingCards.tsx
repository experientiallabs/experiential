import { useEffect, useSyncExternalStore } from "react";
import type { MeetingEntry } from "../../../../main/crew-features/meetings-store.js";
import type { ToolView } from "../../../events.js";
import { clock, meetingsApi, meetingsPage, message, shortDate, useMeetings } from "./state.js";
import { Button, Card } from "../../../ui/index.js";
import { t } from "../../locales/use-locale.js";

const strings = (value: unknown): string[] => Array.isArray(value) ? value.filter((item): item is string => typeof item === "string" && item.trim() !== "") : [];
interface Action { item: string; owner?: string; due?: string }
const actions = (value: unknown): Action[] => Array.isArray(value)
  ? value.flatMap((raw) => {
    const action = (raw ?? {}) as Record<string, unknown>;
    return typeof action.item === "string" && action.item.trim() ? [{ item: action.item, owner: typeof action.owner === "string" ? action.owner : undefined, due: typeof action.due === "string" ? action.due : undefined }] : [];
  })
  : [];

function useNote(id: unknown): MeetingEntry | undefined {
  const { snapshot } = useMeetings();
  return typeof id === "string" ? snapshot?.notes.find((note) => note.id === id) : undefined;
}

function OpenNote({ id }: { id: unknown }) {
  if (typeof id !== "string") return null;
  return <Button size="sm" variant="ghost" className="meetings-card-open" onClick={() => meetingsPage.open(id)}>{t("voice.meetings.openNote")}</Button>;
}

/**
 * The notes cards on screen, by note id. A bot that reads a note and then posts notes for it would
 * show two cards for one meeting; the notes card is the fuller one, so the read card steps aside.
 */
const posted = new Map<string, number>();
const listeners = new Set<() => void>();
const postedStore = {
  subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener); }; },
  change(id: string, step: 1 | -1) {
    const next = (posted.get(id) ?? 0) + step;
    if (next > 0) posted.set(id, next); else posted.delete(id);
    for (const listener of listeners) listener();
  },
};
function usePostedNote(id: unknown) {
  useEffect(() => {
    if (typeof id !== "string") return;
    postedStore.change(id, 1);
    return () => postedStore.change(id, -1);
  }, [id]);
}
const useHasNotesCard = (id: string | undefined) => useSyncExternalStore(postedStore.subscribe, () => id !== undefined && posted.has(id));

function List({ title, items }: { title: string; items: string[] }) {
  if (!items.length) return null;
  return <section className="meetings-card-part" aria-label={title}><h4>{title}</h4><ul>{items.map((item, index) => <li key={index}>{item}</li>)}</ul></section>;
}

/** The notes a bot wrote with `post_meeting_notes`: summary, decisions, action items, questions, attendees. */
export function MeetingNotesCard({ tool }: { tool: ToolView }) {
  const note = useNote(tool.args.note_id);
  usePostedNote(tool.error ? undefined : tool.args.note_id);
  const title = typeof tool.args.title === "string" && tool.args.title.trim() ? tool.args.title : note?.title ?? t("voice.meetings.title");
  if (tool.error) return <Card className="meetings-card" aria-label={t("voice.meetings.title")}><p className="meetings-meta">{t("voice.meetings.saveFailed", { problem: tool.output })}</p></Card>;
  const attendees = strings(tool.args.attendees);
  const people = attendees.length ? attendees : note?.speakers ?? [];
  const facts = [note ? shortDate(note.date) : null, note ? clock(note.durationMs) : null, people.length ? people.join(", ") : null].filter(Boolean).join(" · ");
  const items = actions(tool.args.action_items);
  return <Card className="meetings-card" aria-label={t("voice.meetings.title")}>
    <header><span className="meetings-card-head"><strong>{title}</strong>{facts && <span className="meetings-meta">{facts}</span>}</span>{tool.done && <OpenNote id={tool.args.note_id} />}</header>
    {!tool.done ? <p className="meetings-meta">{t("voice.meetings.writing")}</p> : <>
      {typeof tool.args.summary === "string" && <p className="meetings-card-summary">{tool.args.summary}</p>}
      <List title={t("voice.meetings.decisions")} items={strings(tool.args.decisions)} />
      {items.length > 0 && <section className="meetings-card-part" aria-label={t("voice.meetings.actionItems")}><h4>{t("voice.meetings.actionItems")}</h4><ul>
        {items.map((action, index) => <li key={index}>{action.owner && <strong>{action.owner}</strong>}{action.item}{action.due && <span className="meetings-meta"> · {action.due}</span>}</li>)}
      </ul></section>}
      <List title={t("voice.meetings.openQuestions")} items={strings(tool.args.open_questions)} />
      {note?.excerpt && <p className="meetings-card-excerpt">{note.excerpt}</p>}
    </>}
  </Card>;
}

/** A note a bot read: one line with its title, date, length and speakers. */
export function MeetingReadCard({ tool }: { tool: ToolView }) {
  const note = useNote(tool.args.note_id);
  const covered = useHasNotesCard(note?.id);
  if (!note || covered) return null;
  return <Card padding="compact" className="meetings-card" aria-label={t("voice.meetings.note")}>
    <header><span className="meetings-card-head"><strong>{note.title}</strong><span className="meetings-meta">{[shortDate(note.date), clock(note.durationMs), note.speakers.join(", ")].filter(Boolean).join(" · ")}</span></span><OpenNote id={note.id} /></header>
  </Card>;
}

