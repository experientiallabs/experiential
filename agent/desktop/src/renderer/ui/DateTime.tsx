import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { CalendarDays, ChevronLeft, ChevronRight, Clock } from "lucide-react";
import { addDays, addMonths, firstDayOfWeek, localDate, monthGrid, parseTime, sameMonth, startOfWeek, timeSteps, today, validDay } from "./calendar.js";
import { IconButton } from "./IconButton.js";
import { Popover } from "./Popover.js";
import { rectOf, type Rect } from "./position.js";
import { useUiText } from "./text.js";

export type DateTimeMode = "date" | "time" | "datetime";

const lang = () => typeof document !== "undefined" && document.documentElement.lang ? document.documentElement.lang : undefined;
const rtl = (element: Element | null) => !!element && getComputedStyle(element).direction === "rtl";

/** Splits a value ("2026-03-04", "09:30" or "2026-03-04T09:30") into its day and time; either may be "". */
export function splitValue(mode: DateTimeMode, value: string): { day: string; time: string } {
  if (mode === "time") return { day: "", time: parseTime(value) ?? "" };
  const [day = "", time = ""] = value.split("T");
  return { day: validDay(day) ?? "", time: mode === "datetime" ? parseTime(time) ?? "" : "" };
}

/** The value as people read it in the window's language: "4 Mar 2026", "09:30" or "9:30 AM", or both. */
export function formatValue(mode: DateTimeMode, value: string, language = lang()): string {
  const { day, time } = splitValue(mode, value);
  if (mode === "time") return time ? new Intl.DateTimeFormat(language, { timeStyle: "short" }).format(localDate("2000-01-01", time)) : "";
  if (!day) return "";
  return new Intl.DateTimeFormat(language, mode === "date" ? { dateStyle: "medium" } : { dateStyle: "medium", timeStyle: "short" }).format(localDate(day, time || "00:00"));
}

/**
 * A date, a time, or both, replacing the native date and time inputs (no OS picker). A field button
 * that looks like `Select` opens a popover: a month grid for the day (arrows, Page Up and Down for a month,
 * with Shift for a year, Home and End for the week, Enter to choose, Escape to close), and for the time a
 * typed hh:mm with a list of `step`-minute times. Values are the native inputs' strings ("YYYY-MM-DD",
 * "HH:MM", "YYYY-MM-DDTHH:MM", "" when empty) so a form keeps its state as it was; text follows the
 * document's language and direction. `min` is the first day that can be chosen.
 */
export function DateTimeField({ mode, value, onChange, label, id, disabled, clearable, min, step = 30, className }: {
  mode: DateTimeMode; value: string; onChange(value: string): void; label: string; id?: string; disabled?: boolean;
  clearable?: boolean; min?: string; step?: number; className?: string;
}) {
  const words = useUiText();
  const trigger = useRef<HTMLButtonElement>(null);
  const [anchor, setAnchor] = useState<Rect | null>(null);
  const closedByPress = useRef(false);
  const { day, time } = splitValue(mode, value);
  const text = formatValue(mode, value);
  const shown = text || (mode === "time" ? words.chooseTime : words.chooseDate);
  const close = () => {
    setAnchor(null);
    // The popover closes on a press outside it; when that press is on this field, its click must not reopen it.
    const press = typeof window !== "undefined" ? window.event : undefined;
    closedByPress.current = press?.type === "pointerdown" && !!trigger.current?.contains(press.target as Node);
    // Back to the field when the popover took focus with it (Escape, a choice); an outside click keeps its own target.
    requestAnimationFrame(() => { const active = document.activeElement; if (!active || active === document.body || active.tagName === "DIALOG" || !active.isConnected) trigger.current?.focus(); });
  };
  const finish = () => { setAnchor(null); trigger.current?.focus(); };
  const set = (next: { day?: string; time?: string }, done: boolean) => {
    const nextDay = next.day ?? day, nextTime = next.time ?? time;
    if (mode === "date") onChange(nextDay);
    else if (mode === "time") onChange(nextTime);
    else onChange(nextDay || nextTime ? `${nextDay || (min && min > today() ? min : today())}T${nextTime || "09:00"}` : "");
    if (done) finish();
  };
  const end = rtl(trigger.current);
  return <>
    <button ref={trigger} id={id} type="button" disabled={disabled} className={["ui-select ui-datetime", className].filter(Boolean).join(" ")}
      aria-haspopup="dialog" aria-expanded={anchor !== null} aria-label={`${label}: ${shown}`}
      onClick={(event) => {
        if (closedByPress.current || anchor) { closedByPress.current = false; setAnchor(null); return; }
        setAnchor(rectOf(event.currentTarget));
      }}
      onKeyDown={(event) => { if (event.key === "ArrowDown") { event.preventDefault(); setAnchor(rectOf(event.currentTarget)); } }}>
      <span className="ui-chip-icon" aria-hidden="true">{mode === "time" ? <Clock size={14} /> : <CalendarDays size={14} />}</span>
      <span className="ui-select-value" data-placeholder={text ? undefined : ""}>{shown}</span>
    </button>
    {anchor && <Popover anchor={anchor} close={close} label={label} align={end ? "end" : "start"} className="ui-datetime-pop">
      <div className="ui-datetime-body">
        {mode !== "time" && <Calendar day={day} min={min} choose={(next) => set({ day: next }, mode === "date")} />}
        {mode === "datetime" && <span className="ui-datetime-divider" aria-hidden="true" />}
        {mode !== "date" && <TimeColumn time={time} step={step} focus={mode === "time"} choose={(next) => set({ time: next }, true)} />}
      </div>
      {(mode !== "time" || clearable) && <div className="ui-datetime-foot">
        {mode !== "time" && <button type="button" className="ui-datetime-action" onClick={() => set({ day: min && min > today() ? min : today() }, mode === "date")}>{words.today}</button>}
        {clearable && value && <button type="button" className="ui-datetime-action ui-datetime-clear" onClick={() => { onChange(""); finish(); }}>{words.clear}</button>}
      </div>}
    </Popover>}
  </>;
}

/** One month of days, six weeks tall, with a roving focus (only the cursor day is in the tab order). */
function Calendar({ day, min, choose }: { day: string; min?: string; choose(day: string): void }) {
  const words = useUiText();
  const language = lang();
  const firstDay = useMemo(() => firstDayOfWeek(language), [language]);
  const [cursor, setCursor] = useState(() => day || (min && min > today() ? min : today()));
  const grid = useRef<HTMLDivElement>(null);
  const moved = useRef(false);
  const focusCursor = () => grid.current?.querySelector<HTMLElement>(`[data-date="${cursor}"]`)?.focus();
  // On open the popover is still hidden while it measures itself, so the first focus waits a frame.
  useEffect(() => { const frame = requestAnimationFrame(focusCursor); return () => cancelAnimationFrame(frame); }, []);
  useLayoutEffect(() => { if (moved.current) focusCursor(); moved.current = false; }, [cursor]);
  const days = monthGrid(cursor, firstDay);
  const heading = new Intl.DateTimeFormat(language, { month: "long", year: "numeric" }).format(localDate(cursor));
  const weekdays = days.slice(0, 7).map((entry) => ({ short: new Intl.DateTimeFormat(language, { weekday: "narrow" }).format(localDate(entry)), long: new Intl.DateTimeFormat(language, { weekday: "long" }).format(localDate(entry)) }));
  const full = new Intl.DateTimeFormat(language, { dateStyle: "full" });
  const now = today();
  // Days before `min` cannot be chosen or focused, so the keyboard stops at `min`.
  const go = (next: string, focus = true) => { moved.current = focus; setCursor(min && next < min ? min : next); };
  function keys(event: KeyboardEvent<HTMLDivElement>) {
    const back = rtl(event.currentTarget) ? 1 : -1;
    const next = event.key === "ArrowLeft" ? addDays(cursor, back) : event.key === "ArrowRight" ? addDays(cursor, -back)
      : event.key === "ArrowUp" ? addDays(cursor, -7) : event.key === "ArrowDown" ? addDays(cursor, 7)
      : event.key === "PageUp" ? addMonths(cursor, event.shiftKey ? -12 : -1) : event.key === "PageDown" ? addMonths(cursor, event.shiftKey ? 12 : 1)
      : event.key === "Home" ? startOfWeek(cursor, firstDay) : event.key === "End" ? addDays(startOfWeek(cursor, firstDay), 6) : null;
    if (!next) return;
    event.preventDefault();
    go(next);
  }
  return <div className="ui-cal">
    <div className="ui-cal-head">
      <IconButton size={24} label={words.previousMonth} icon={<ChevronLeft size={16} />} className="ui-cal-step" onClick={() => go(addMonths(cursor, -1), false)} />
      <span className="ui-cal-title" aria-live="polite">{heading}</span>
      <IconButton size={24} label={words.nextMonth} icon={<ChevronRight size={16} />} className="ui-cal-step" onClick={() => go(addMonths(cursor, 1), false)} />
    </div>
    <div ref={grid} role="grid" aria-label={heading} className="ui-cal-grid" onKeyDown={keys}>
      <div role="row" className="ui-cal-row">{weekdays.map((entry, index) => <span key={index} role="columnheader" aria-label={entry.long} className="ui-cal-weekday">{entry.short}</span>)}</div>
      {[0, 1, 2, 3, 4, 5].map((week) => <div key={week} role="row" className="ui-cal-row">{days.slice(week * 7, week * 7 + 7).map((entry) => {
        const selected = entry === day;
        return <span key={entry} role="gridcell" aria-selected={selected}>
          <button type="button" className="ui-cal-day" data-date={entry} tabIndex={entry === cursor ? 0 : -1} disabled={!!min && entry < min}
            data-outside={sameMonth(entry, cursor) ? undefined : ""} data-today={entry === now ? "" : undefined} data-selected={selected ? "" : undefined}
            aria-label={full.format(localDate(entry))} aria-current={entry === now ? "date" : undefined}
            onClick={() => { setCursor(entry); choose(entry); }}>{localDate(entry).getDate().toLocaleString(language)}</button>
        </span>;
      })}</div>)}
    </div>
  </div>;
}

/** A typed hh:mm (any common spelling, checked on Enter or leaving the field) above the day's times every `step` minutes. */
function TimeColumn({ time, step, focus, choose }: { time: string; step: number; focus: boolean; choose(time: string): void }) {
  const words = useUiText();
  const language = lang();
  const format = new Intl.DateTimeFormat(language, { hour: "numeric", minute: "2-digit" });
  // The typed time reads like the list ("1:00 PM" or "13:00") whenever that spelling reads back; else plain hh:mm.
  const spell = (value: string) => { const local = value ? format.format(localDate("2000-01-01", value)) : ""; return parseTime(local) === value ? local : value; };
  const [typed, setTyped] = useState(() => spell(time));
  const [invalid, setInvalid] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const steps = useMemo(() => timeSteps(step), [step]);
  // The chosen time (or the step before it) is in view, and in the tab order.
  const near = steps.reduce((best, entry) => entry <= (time || "09:00") ? entry : best, steps[0]!);
  useEffect(() => {
    const row = list.current?.querySelector<HTMLElement>(`[data-time="${near}"]`);
    if (row && list.current) list.current.scrollTop = row.offsetTop - list.current.offsetTop - 34;
    if (!focus) return;
    const frame = requestAnimationFrame(() => input.current?.focus());
    return () => cancelAnimationFrame(frame);
  }, []);
  const commit = (done: boolean) => {
    if (!typed.trim()) { setInvalid(false); return; }
    const parsed = parseTime(typed);
    setInvalid(!parsed);
    if (parsed) { setTyped(spell(parsed)); if (done || parsed !== time) choose(parsed); }
  };
  function keys(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp" && event.key !== "Home" && event.key !== "End") return;
    const rows = [...(list.current?.querySelectorAll<HTMLElement>("[role=option]") ?? [])];
    const at = rows.indexOf(document.activeElement as HTMLElement);
    const next = event.key === "Home" ? 0 : event.key === "End" ? rows.length - 1 : Math.max(0, Math.min(rows.length - 1, at + (event.key === "ArrowDown" ? 1 : -1)));
    event.preventDefault();
    rows[next]?.focus();
    rows[next]?.scrollIntoView({ block: "nearest" });
  }
  return <div className="ui-time">
    <input ref={input} className="ui-time-input" value={typed} inputMode="numeric" maxLength={12} placeholder="09:30" aria-label={words.time} aria-invalid={invalid || undefined}
      onChange={(event) => { setTyped(event.target.value); setInvalid(false); }} onBlur={() => commit(false)}
      onKeyDown={(event) => {
        if (event.key === "Enter") { event.preventDefault(); commit(true); }
        else if (event.key === "ArrowDown") { event.preventDefault(); list.current?.querySelector<HTMLElement>(`[data-time="${near}"]`)?.focus(); }
      }} />
    {invalid && <p role="alert" className="ui-time-problem">{words.invalidTime}</p>}
    <div ref={list} role="listbox" aria-label={words.time} className="ui-time-list" onKeyDown={keys}>
      {steps.map((entry) => <button key={entry} type="button" role="option" aria-selected={entry === time} data-time={entry} tabIndex={entry === near ? 0 : -1}
        className="ui-time-option" onClick={() => choose(entry)}>{format.format(localDate("2000-01-01", entry))}</button>)}
    </div>
  </div>;
}
