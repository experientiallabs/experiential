/** The Calendar view: a day or week grid of what runs when, a mini month, and bots to drag onto a time. */
import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import type { CrewChat } from "../../../shared.js";
import type { AutomationsSnapshot } from "../../../main/crew/automations/types.js";
import { describeSchedule, wallClock, zonedEpoch } from "../../../main/crew/automations/schedule.js";
import { BotAvatar, ChannelAvatar } from "../Avatar.js";
import { currentLocale, useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { HOUR_PX, MIN_BLOCK_PX, addDays, layoutDay, monthGrid, project, rangeDays, rangeTitle, resizedMinutes, retime, startOfDay, timeAt, zoneLabel, type CalendarItem } from "./calendar.js";
import { chatChoices, chatName, chatKey, durationText, problemText, runStatusWord, sameChat, statusWord, type Entry } from "./logic.js";
import { act, api, closePage, setPage } from "./store.js";
import { QuickCreate, type QuickSlot } from "./QuickCreate.js";
import { LinkButton, Segmented } from "./ui.js";
import { Button, IconButton } from "../../ui/index.js";

const CHAT_TYPE = "application/x-crew-chat";
const ITEM_TYPE = "application/x-crew-automation";
/** "9 AM" in English, "09" or "9時" elsewhere: the hour as the window's language writes it. */
const hourLabel = (hour: number) => new Intl.DateTimeFormat(currentLocale(), { hour: "numeric", timeZone: "UTC" }).format(Date.UTC(2024, 0, 1, hour));
/** Monday-first one-letter weekday names (2024-01-01 was a Monday). */
const weekLetters = () => Array.from({ length: 7 }, (_, index) => new Intl.DateTimeFormat(currentLocale(), { weekday: "narrow", timeZone: "UTC" }).format(Date.UTC(2024, 0, 1 + index)));

function MiniMonth({ anchor, timeZone, now, pick }: { anchor: number; timeZone: string; now: number; pick: (day: number) => void }) {
  const t = useT();
  const wall = wallClock(anchor, timeZone);
  const [month, setMonth] = useState({ year: wall.year, month: wall.month });
  useEffect(() => setMonth({ year: wall.year, month: wall.month }), [wall.year, wall.month]);
  const today = wallClock(now, timeZone);
  const shift = (by: number) => setMonth((current) => { const date = new Date(Date.UTC(current.year, current.month - 1 + by, 1)); return { year: date.getUTCFullYear(), month: date.getUTCMonth() + 1 }; });
  const title = new Intl.DateTimeFormat(`${currentLocale()}-u-ca-gregory`, { month: "long", year: "numeric", timeZone: "UTC" }).format(Date.UTC(month.year, month.month - 1, 1));
  return <div className="text-xs">
    <div className="mb-2 flex items-center"><span className="flex-1 font-semibold">{title}</span>
      <IconButton size={24} label={t("automations.calendar.previousMonth")} icon={<ChevronLeft size={14}  />} onClick={() => shift(-1)} />
      <IconButton size={24} label={t("automations.calendar.nextMonth")} icon={<ChevronRight size={14}  />} onClick={() => shift(1)} /></div>
    <div className="grid grid-cols-7 text-center">
      {weekLetters().map((day, index) => <span key={index} className="py-1 text-meta text-muted">{day}</span>)}
      {monthGrid(month.year, month.month).map((cell) => {
        const selected = cell.year === wall.year && cell.month === wall.month && cell.day === wall.day;
        const isToday = cell.year === today.year && cell.month === today.month && cell.day === today.day;
        return <button key={`${cell.month}-${cell.day}`} type="button" onClick={() => pick(zonedEpoch(cell.year, cell.month, cell.day, 12, 0, timeZone))}
          aria-current={selected ? "date" : undefined}
          className={`mx-auto grid size-6 place-items-center rounded-control tabular-nums ${selected ? "bg-accent-soft font-semibold text-accent" : isToday ? "font-semibold text-accent hover:bg-hover" : cell.inMonth ? "hover:bg-hover" : "text-muted-2 hover:bg-hover"}`}>{cell.day}</button>;
      })}
    </div>
  </div>;
}

function Block({ item, entry, style, height, timeZone, open, resize }: {
  item: CalendarItem; entry: Entry | undefined; style: React.CSSProperties; height: number; timeZone: string; open: () => void; resize: (minutes: number) => void;
}) {
  const t = useT();
  const [live, setLive] = useState<number | null>(null);
  const time = new Intl.DateTimeFormat(currentLocale(), { timeZone, hour: "numeric", minute: "2-digit" }).format(item.at);
  const tone = item.kind === "wait" ? "bg-surface-subtle text-ink-soft" : item.needs ? "bg-danger/12 text-danger"
    : item.kind === "run" ? (item.status === "failed" || item.status === "limit" || item.status === "refused" ? "bg-danger/8 text-danger opacity-80" : "bg-surface-subtle text-muted")
    : item.paused ? "bg-surface-subtle text-muted" : "bg-accent-soft text-ink";
  const sub = item.kind === "wait" ? t("automations.calendar.checkBack") : item.kind === "run" ? (item.status ? runStatusWord(item.status) : "") : item.needs ? statusWord("needs") : item.paused ? statusWord("paused") : time;
  const resizable = item.kind === "next" && !!entry;
  const minutes = live ?? entry?.durationMinutes ?? 30;
  function startResize(event: React.PointerEvent) {
    event.preventDefault(); event.stopPropagation();
    const startY = event.clientY;
    let next = minutes;
    const move = (moved: PointerEvent) => { next = resizedMinutes(0, height + moved.clientY - startY); setLive(next); };
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); setLive(null); if (next !== entry?.durationMinutes) resize(next); };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
  }
  const shown = live === null ? style : { ...style, height: Math.max(MIN_BLOCK_PX, (live / 60) * HOUR_PX) - 2 };
  return <div style={shown} className={`group absolute overflow-hidden rounded-control ${tone}`} onClick={(event) => event.stopPropagation()}>
    <button type="button" draggable={!!item.movable && !!entry} title={`${item.title} · ${time}`}
      onDragStart={(event) => { event.dataTransfer.setData(ITEM_TYPE, JSON.stringify({ id: item.automationId, at: item.at })); event.dataTransfer.effectAllowed = "move"; }}
      onClick={open} className="flex size-full min-w-0 flex-col items-stretch justify-start px-1.5 py-[3px] text-start text-[12px] leading-4 hover:brightness-95">
      <span className="block truncate"><span className="font-medium">{item.title}</span><span className="opacity-75"> · {live === null ? sub : durationText(live * 60_000)}</span></span>
    </button>
    {resizable && <div role="slider" tabIndex={0} aria-label={t("automations.calendar.resize", { name: item.title })} aria-valuemin={5} aria-valuemax={240} aria-valuenow={minutes} aria-valuetext={t("automations.panel.minutes", { count: minutes })}
      onPointerDown={startResize}
      onKeyDown={(event) => { if (event.key === "ArrowDown" || event.key === "ArrowUp") { event.preventDefault(); resize(Math.max(5, Math.min(240, minutes + (event.key === "ArrowDown" ? 15 : -15)))); } }}
      className="absolute inset-x-0 bottom-0 h-1.5 cursor-ns-resize opacity-0 group-hover:opacity-100 focus-visible:opacity-100 focus-visible:outline-none"><span className="mx-auto mt-0.5 block h-0.5 w-6 bg-current opacity-50" /></div>}
  </div>;
}

export function CalendarView({ view, snapshot, entries, filter }: { view: CrewView; snapshot: AutomationsSnapshot; entries: Entry[]; filter: CrewChat | null }) {
  const t = useT();
  const { timeZone, now } = snapshot;
  const [mode, setMode] = useState<"day" | "week">("week");
  const [anchor, setAnchor] = useState(now);
  const [confirm, setConfirm] = useState<{ entry: Entry; at: number } | null>(null);
  const [problem, setProblem] = useState("");
  const [quick, setQuick] = useState<QuickSlot | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const days = useMemo(() => rangeDays(anchor, mode, timeZone), [anchor, mode, timeZone]);
  const chats = useMemo(() => new Set(entries.map((entry) => chatKey(entry.chat))), [entries]);
  const { items, bands } = useMemo(() => project(snapshot, entries, days, now, (chat) => !filter || sameChat(chat, filter) || chats.has(chatKey(chat))), [snapshot, entries, days, now, filter, chats]);
  const byId = new Map(entries.map((entry) => [entry.id, entry]));
  const today = startOfDay(now, timeZone);
  // Open at the first thing on the grid this week, or 8 AM when it starts later, with that hour's label in full view.
  useEffect(() => {
    const hours = items.filter((item) => item.kind !== "run").map((item) => wallClock(item.at, timeZone).hour);
    scroller.current?.scrollTo({ top: Math.max(0, Math.min(8, ...hours) * HOUR_PX - 16) });
  }, [mode, days[0]]);
  const defaultChat = filter ?? view.selected ?? chatChoices(view.roster)[0]?.chat;

  function openItem(item: CalendarItem) {
    if (item.automationId && byId.has(item.automationId)) setPage({ panel: item.automationId });
    else { view.select(item.chat); closePage(); }
  }
  function create(at: number, chat: CrewChat | undefined) {
    setPage({ editing: { kind: "editor", id: null, preset: { chat, at, kind: "schedule" } } });
  }
  async function move(entry: Entry, at: number) {
    setProblem(""); setConfirm(null);
    const schedule = entry.schedule && retime(entry.schedule, at, entry.timeZone);
    if (!schedule) return;
    try { await act(() => api.save(entry.id, { schedule })); } catch (error) { setProblem(problemText(error)); }
  }
  function drop(event: DragEvent<HTMLDivElement>, day: number) {
    event.preventDefault();
    const at = timeAt(day, event.clientY - event.currentTarget.getBoundingClientRect().top, timeZone);
    const chat = event.dataTransfer.getData(CHAT_TYPE);
    if (chat) { create(at, JSON.parse(chat) as CrewChat); return; }
    const moved = event.dataTransfer.getData(ITEM_TYPE);
    const entry = moved ? byId.get((JSON.parse(moved) as { id: string }).id) : undefined;
    if (!entry?.schedule) return;
    if (entry.schedule.kind === "once") void move(entry, at);
    else setConfirm({ entry, at });
  }
  const step = (by: number) => setAnchor(addDays(startOfDay(anchor, timeZone), by * (mode === "week" ? 7 : 1), timeZone) + 12 * 3_600_000);
  const timeOf = (at: number) => new Intl.DateTimeFormat(currentLocale(), { timeZone, hour: "numeric", minute: "2-digit" }).format(at);
  const bots = view.roster.bots.filter((bot) => !bot.hidden);

  return <div className="flex min-h-0 min-w-0 flex-1 flex-col">
    <div className="flex flex-wrap items-center gap-2 border-b border-line px-5 py-2">
      <IconButton label={t(mode === "week" ? "automations.calendar.previousWeek" : "automations.calendar.previousDay")} icon={<ChevronLeft size={16}  />} onClick={() => step(-1)} />
      <IconButton label={t(mode === "week" ? "automations.calendar.nextWeek" : "automations.calendar.nextDay")} icon={<ChevronRight size={16}  />} onClick={() => step(1)} />
      <h2 className="min-w-0 truncate text-sm font-semibold" aria-live="polite">{rangeTitle(days, timeZone, currentLocale())}</h2>
      <Button size="sm" onClick={() => setAnchor(now)}>{t("automations.calendar.today")}</Button>
      {confirm && <p className="flex items-center gap-1 text-xs">{t("automations.calendar.moveConfirm", { name: confirm.entry.name, time: timeOf(confirm.at) })}
        <LinkButton tone="accent" onClick={() => void move(confirm.entry, confirm.at)}>{t("automations.calendar.move")}</LinkButton><LinkButton onClick={() => setConfirm(null)}>{t("common.cancel")}</LinkButton></p>}
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      <span className="ms-auto" />
      <Segmented<"day" | "week"> label={t("automations.calendar.range")} value={mode} options={[{ value: "day", label: t("automations.calendar.day") }, { value: "week", label: t("automations.calendar.week") }]} onChange={setMode} />
    </div>
    <div className="flex min-h-0 flex-1">
      <aside className="flex w-56 shrink-0 flex-col gap-5 overflow-y-auto border-e border-line p-4 max-[1000px]:hidden" aria-label={t("automations.calendar.tools")}>
        <MiniMonth anchor={anchor} timeZone={timeZone} now={now} pick={setAnchor} />
        <section aria-label={t("automations.calendar.dragBot")} className="flex flex-col gap-0.5">
          <h3 className="mb-1 text-xs font-semibold text-muted">{t("automations.calendar.dragOnto")}</h3>
          {[...bots.map((bot) => ({ chat: { kind: "bot" as const, id: bot.id }, avatar: <BotAvatar bot={bot} size={24} />, name: bot.name })),
            ...view.roster.channels.map((channel) => ({ chat: { kind: "channel" as const, id: channel.id }, avatar: <ChannelAvatar size={24} />, name: channel.name }))]
            .map(({ chat, avatar, name }) => <div key={chatKey(chat)} draggable role="button" tabIndex={0} aria-label={t("automations.calendar.scheduleName", { name })}
              onDragStart={(event) => { event.dataTransfer.setData(CHAT_TYPE, JSON.stringify(chat)); event.dataTransfer.effectAllowed = "copy"; }}
              onKeyDown={(event) => { if (event.key === "Enter") create(Math.ceil(now / 3_600_000) * 3_600_000, chat); }}
              className="flex cursor-grab items-center gap-2 rounded-control px-1.5 py-1.5 text-xs hover:bg-hover">{avatar}<span className="truncate">{name}</span></div>)}
        </section>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex shrink-0 overflow-hidden border-b border-line [scrollbar-gutter:stable]">
          <span className="w-14 shrink-0 self-end pb-1 pe-2 text-end text-meta text-muted">{zoneLabel(timeZone, now, currentLocale())}</span>
          {days.map((day) => {
            const isToday = day === today;
            return <div key={day} className="flex min-w-0 flex-1 flex-col items-center border-s border-line py-1.5">
              <span className={`text-meta font-medium ${isToday ? "text-accent" : "text-muted"}`}>{new Intl.DateTimeFormat(currentLocale(), { timeZone, weekday: "short" }).format(day)}</span>
              <span className={`grid size-6 place-items-center rounded-control text-[13px] tabular-nums ${isToday ? "bg-accent-soft font-semibold text-accent" : ""}`}>{wallClock(day, timeZone).day}</span>
            </div>;
          })}
        </div>
        {bands.length > 0 && <div className="flex shrink-0 flex-col gap-0.5 overflow-hidden border-b border-line py-1 [scrollbar-gutter:stable]">
          {/* A rule that fires more than hourly is one all-day row across the range, not a chip per day. */}
          {[...new Map(bands.map((band) => [band.automationId, band])).values()].map((band) => {
            const entry = byId.get(band.automationId);
            const label = entry?.schedule ? `${entry.name} · ${describeSchedule(entry.schedule, entry.timeZone)}` : band.title;
            return <div key={band.automationId} className="flex">
              <span className="w-14 shrink-0" />
              <button type="button" title={label} onClick={() => setPage({ panel: band.automationId })}
                className={`mx-0.5 min-w-0 flex-1 truncate rounded-control px-2 py-0.5 text-start text-[12px] leading-4 ${band.paused ? "bg-surface-subtle text-muted" : "bg-accent-soft text-ink"}`}>{label}</button>
            </div>;
          })}
        </div>}
        <div ref={scroller} className="relative min-h-0 flex-1 overflow-y-auto">
          <div className="flex" style={{ height: 24 * HOUR_PX }}>
            <div className="relative w-14 shrink-0">{Array.from({ length: 23 }, (_, index) => <span key={index} style={{ top: (index + 1) * HOUR_PX - 7 }} className="absolute end-2 text-meta text-muted">{hourLabel(index + 1)}</span>)}</div>
            {days.map((day) => <div key={day} role="presentation" className="relative min-w-0 flex-1 border-s border-line"
              onDragOver={(event) => { event.preventDefault(); }} onDrop={(event) => drop(event, day)}
              onClick={(event) => setQuick({ at: timeAt(day, event.clientY - event.currentTarget.getBoundingClientRect().top, timeZone), chat: defaultChat, x: event.clientX, y: event.clientY })}>
              {Array.from({ length: 24 }, (_, hour) => <div key={hour} style={{ top: hour * HOUR_PX }} className="pointer-events-none absolute inset-x-0 border-t border-line" />)}
              {layoutDay(items.filter((item) => item.at >= day && item.at < addDays(day, 1, timeZone)), day).map(({ item, top, height, lane, lanes }) =>
                <Block key={item.key} item={item} entry={item.automationId ? byId.get(item.automationId) : undefined} timeZone={timeZone} open={() => openItem(item)}
                  height={height} resize={(minutes) => void act(() => api.save(item.automationId!, { durationMinutes: minutes })).catch((error) => setProblem(problemText(error)))}
                  style={{ top, height: height - 2, left: `calc(${(lane / lanes) * 100}% + 2px)`, width: `calc(${100 / lanes}% - 4px)` }} />)}
              {day === today && <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 z-[1] h-px bg-danger" style={{ top: ((now - day) / 3_600_000) * HOUR_PX }} />}
            </div>)}
          </div>
        </div>
      </div>
    </div>
    {quick && <QuickCreate slot={quick} roster={view.roster} timeZone={timeZone} close={() => setQuick(null)}
      timeText={new Intl.DateTimeFormat(currentLocale(), { timeZone, weekday: "short", hour: "numeric", minute: "2-digit" }).format(quick.at)} />}
    <p className="sr-only">{entries.filter((entry) => entry.schedule).map((entry) => t("automations.calendar.srItem", { name: entry.name, schedule: describeSchedule(entry.schedule!, entry.timeZone), chat: chatName(view.roster, entry.chat) })).join(". ")}</p>
  </div>;
}
