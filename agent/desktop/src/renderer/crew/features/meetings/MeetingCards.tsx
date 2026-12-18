import type { MeetingEntry } from "../../../../main/crew-features/meetings-store.js";
import type { ToolView } from "../../../events.js";
import { clock, meetingsApi, meetingsPage, message, shortDate, useMeetings } from "./state.js";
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
  return <button type="button" className="button" onClick={() => meetingsPage.open(id)}>{t("voice.meetings.openNote")}</button>;
}

function List({ title, items }: { title: string; items: string[] }) {
  if (!items.length) return null;
  return <section className="meetings-card-part" aria-label={title}><h4>{title}</h4><ul>{items.map((item, index) => <li key={index}>{item}</li>)}</ul></section>;
}

/** The notes a bot wrote with `post_meeting_notes`: summary, decisions, action items, questions, attendees. */
export function MeetingNotesCard({ tool }: { tool: ToolView }) {
  const note = useNote(tool.args.note_id);
  const title = typeof tool.args.title === "string" && tool.args.title.trim() ? tool.args.title : note?.title ?? t("voice.meetings.title");
  if (tool.error) return <section className="meetings-card" aria-label={t("voice.meetings.title")}><p className="meetings-meta">{t("voice.meetings.saveFailed", { problem: tool.output })}</p></section>;
  const attendees = strings(tool.args.attendees);
  const people = attendees.length ? attendees : note?.speakers ?? [];
  const facts = [note ? shortDate(note.date) : null, note ? clock(note.durationMs) : null, people.length ? people.join(", ") : null].filter(Boolean).join(" · ");
  const items = actions(tool.args.action_items);
  return <section className="meetings-card" aria-label={t("voice.meetings.title")}>
    <header><strong>{title}</strong>{facts && <span className="meetings-meta">{facts}</span>}</header>
    {!tool.done ? <p className="meetings-meta">{t("voice.meetings.writing")}</p> : <>
      {typeof tool.args.summary === "string" && <p className="meetings-card-summary">{tool.args.summary}</p>}
      <List title={t("voice.meetings.decisions")} items={strings(tool.args.decisions)} />
      {items.length > 0 && <section className="meetings-card-part" aria-label={t("voice.meetings.actionItems")}><h4>{t("voice.meetings.actionItems")}</h4><ul>
        {items.map((action, index) => <li key={index}>{action.owner && <strong>{action.owner}</strong>}{action.item}{action.due && <span className="meetings-meta"> · {action.due}</span>}</li>)}
      </ul></section>}
      <List title={t("voice.meetings.openQuestions")} items={strings(tool.args.open_questions)} />
      {note?.excerpt && <p className="meetings-card-excerpt">{note.excerpt}</p>}
      <footer><OpenNote id={tool.args.note_id} /></footer>
    </>}
  </section>;
}

/** A note a bot read: one line with its title, date, length and speakers. */
export function MeetingReadCard({ tool }: { tool: ToolView }) {
  const note = useNote(tool.args.note_id);
  if (!note) return null;
  return <section className="meetings-card" data-compact="" aria-label={t("voice.meetings.note")}>
    <header><strong>{note.title}</strong><span className="meetings-meta">{[shortDate(note.date), clock(note.durationMs), note.speakers.join(", ")].filter(Boolean).join(" · ")}</span></header>
    <OpenNote id={note.id} />
  </section>;
}

