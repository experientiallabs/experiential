import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import type { MeetingsApi, MeetingsSnapshot } from "../../../../main/crew-features/meetings.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";

/** The meetings feature's host actions. */
export const meetingsApi = crewFeature<MeetingsApi>("meetings");

export const message = (error: unknown) => (error instanceof Error ? error.message : String(error)).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** The notes list, pending transcriptions and who is writing notes; refreshed on the host's "changed" event. */
export function useMeetings(): { snapshot: MeetingsSnapshot | null; problem: string | null; reload(): void } {
  const [snapshot, setSnapshot] = useState<MeetingsSnapshot | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const reload = useCallback(() => {
    void meetingsApi.snapshot().then((next) => { setSnapshot(next); setProblem(null); }, (error) => setProblem(message(error)));
  }, []);
  useEffect(reload, [reload]);
  useCrewFeatureEvent("meetings", "changed", reload);
  return { snapshot, problem, reload };
}

/** Whether the Meeting notes page is open, and on which note. One per window. */
interface PageState { open: boolean; noteId: string | null }
let page: PageState = { open: false, noteId: null };
const listeners = new Set<() => void>();
export const meetingsPage = {
  get: () => page,
  open(noteId: string | null = null) { page = { open: true, noteId: noteId ?? page.noteId }; listeners.forEach((listener) => listener()); },
  select(noteId: string | null) { page = { ...page, noteId }; listeners.forEach((listener) => listener()); },
  close() { page = { ...page, open: false }; listeners.forEach((listener) => listener()); },
  subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener); }; },
};
export const useMeetingsPage = () => useSyncExternalStore(meetingsPage.subscribe, meetingsPage.get);

/** `m:ss`, or `h:mm:ss` from an hour. */
export function clock(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

/** "Dec 17" (with the year when it is not this year). */
export function shortDate(day: string): string {
  const [year, month, date] = day.split("-").map(Number);
  if (!year || !month || !date) return day;
  const at = new Date(year, month - 1, date);
  return at.toLocaleDateString("en-US", { month: "short", day: "numeric", ...(year === new Date().getFullYear() ? {} : { year: "numeric" }) });
}

export const AUDIO_EXTENSIONS = ["mp3", "m4a", "wav", "webm", "ogg", "oga", "opus", "flac", "mp4", "aac", "mpga", "mpeg"];
export const AUDIO_MAX_BYTES = 100 * 1024 * 1024;
