import type { CrewChat } from "../../shared.js";
import { translate } from "../../renderer/crew/locales/index.js";
import { CalendarPoller, calendarSources, readFeed, type CalendarFeed, type CalendarMeeting, type CalendarSource } from "./meetings-calendar.js";
import { notifyCrew, runningShell } from "./shell/index.js";
import type { CrewFeatureContext } from "./types.js";

/** The calendar feed's handlers, part of the meetings feature's API. */
export interface MeetingsCalendarApi {
  calendar(): Promise<CalendarFeed>;
  /** Turns the feed on or off, or changes whose calendar tool it polls and how often. */
  setCalendar(change: Partial<Pick<CalendarFeed, "enabled" | "chat" | "connectorId" | "connectorName" | "tool" | "everyMinutes">>): Promise<CalendarFeed>;
  /** The calendar tools a bot's or channel's connectors offer. */
  calendarSources(chat: CrewChat): Promise<CalendarSource[]>;
  /** Polls now, whatever the interval; the meetings it offered. */
  checkCalendar(): Promise<CalendarMeeting[]>;
}

const FILE = "calendar.json";
const pollers = new WeakMap<CrewFeatureContext, CalendarPoller>();

function conversationOf(ctx: CrewFeatureContext, chat: CrewChat): string {
  const record = chat.kind === "bot" ? ctx.roster().bots.find((bot) => bot.id === chat.id) : ctx.roster().channels.find((channel) => channel.id === chat.id);
  if (!record) throw new Error("That bot or channel no longer exists.");
  return record.conversationId;
}
function checkedChat(value: unknown): CrewChat {
  const chat = value as Partial<CrewChat> | null;
  if (!chat || (chat.kind !== "bot" && chat.kind !== "channel") || typeof chat.id !== "string") throw new Error("Choose a bot or a channel.");
  return { kind: chat.kind, id: chat.id };
}

/** The feature's poller: reads and writes `calendar.json`, opens the chosen chat's connectors, asks through Crew's notices. */
export function calendarPoller(ctx: CrewFeatureContext): CalendarPoller {
  let poller = pollers.get(ctx);
  if (!poller) {
    const t = (key: string, vars?: Record<string, string>) => translate(runningShell()?.locale ?? "en", key, vars);
    poller = new CalendarPoller({
      now: Date.now,
      roster: () => ctx.roster(),
      read: async () => readFeed(await ctx.readJson<unknown>(FILE, null)),
      write: (feed) => ctx.writeJson(FILE, feed),
      sessions: (chat, signal) => ctx.connectorSessions(conversationOf(ctx, chat), signal),
      offer: (meeting) => {
        const title = meeting.title || t("notices.calendar.untitled");
        // The window shows "Start notes?" with a button that opens Meetings; the notice reaches the person away from it.
        ctx.emit("calendar-start", { title, link: meeting.link, startsAt: meeting.startsAt });
        if (runningShell()) notifyCrew({ kind: "info", title: t("notices.calendar.title", { meeting: title }), body: t("notices.calendar.body") });
      },
      changed: () => ctx.emit("calendar"),
    });
    pollers.set(ctx, poller);
  }
  return poller;
}

export const calendarHandlers = {
  calendar: async (ctx: CrewFeatureContext) => readFeed(await ctx.readJson<unknown>(FILE, null)),
  setCalendar: async (ctx: CrewFeatureContext, value: unknown) => {
    const change = (value ?? {}) as Record<string, unknown>;
    const current = readFeed(await ctx.readJson<unknown>(FILE, null));
    const next: CalendarFeed = { ...current };
    if (change.chat !== undefined) next.chat = change.chat === null ? null : checkedChat(change.chat);
    for (const key of ["connectorId", "connectorName", "tool"] as const) if (typeof change[key] === "string") next[key] = (change[key] as string).slice(0, 200);
    if (typeof change.everyMinutes === "number") next.everyMinutes = change.everyMinutes;
    if (typeof change.enabled === "boolean") {
      if (change.enabled && (!next.chat || !next.connectorId || !next.tool)) throw new Error("Choose a calendar first.");
      next.enabled = change.enabled;
    }
    // A changed source starts over: its first poll may offer meetings starting now.
    if (next.connectorId !== current.connectorId || next.tool !== current.tool) { next.lastPolledAt = 0; next.problem = null; }
    const saved = readFeed(next);
    await ctx.writeJson(FILE, saved);
    ctx.emit("calendar");
    if (saved.enabled) void calendarPoller(ctx).tick().catch(() => {});
    return saved;
  },
  calendarSources: async (ctx: CrewFeatureContext, chat: unknown) => {
    const signal = AbortSignal.timeout(60_000);
    const sessions = await ctx.connectorSessions(conversationOf(ctx, checkedChat(chat)), signal);
    try { return calendarSources(sessions); } finally { await Promise.allSettled(sessions.map((entry) => entry.session.close())); }
  },
  checkCalendar: (ctx: CrewFeatureContext) => calendarPoller(ctx).tick(true),
};
