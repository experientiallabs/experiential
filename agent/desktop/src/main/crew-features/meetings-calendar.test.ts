import { describe, expect, it, vi } from "vitest";
import { untrustedData } from "../../../../src/runner/untrusted.js";
import type { CrewRoster } from "../../shared.js";
import { CalendarPoller, calendarSources, EMPTY_FEED, meetingsIn, pollArgs, readFeed, startingNow, type CalendarFeed, type CalendarMeeting } from "./meetings-calendar.js";
import type { CrewConnectorSession } from "./types.js";

const NOW = Date.parse("2026-12-18T15:02:00Z");
const events = JSON.stringify({ items: [
  { summary: "Weekly sync", start: { dateTime: "2026-12-18T15:00:00Z" }, hangoutLink: "https://meet.google.com/abc-defg-hij" },
  { summary: "Design review", start: { dateTime: "2026-12-18T15:00:00Z" }, location: "Room 4" },
  { subject: "Customer call", startTime: "2026-12-18T16:00:00Z", onlineMeeting: { joinUrl: "https://teams.microsoft.com/l/meetup-join/123" } },
  { title: "Standup", start: "2026-12-18T14:40:00Z", description: "Join https://acme.zoom.us/j/999" },
] });
const roster = { bots: [{ id: "nova", name: "Nova", conversationId: "conv-nova" }], channels: [] } as unknown as CrewRoster;

function connector(answer: () => string): { session: CrewConnectorSession; call: ReturnType<typeof vi.fn>; close: ReturnType<typeof vi.fn> } {
  const call = vi.fn(async () => answer());
  const close = vi.fn(async () => {});
  return { call, close, session: { id: "calendar", name: "Calendar", session: { call, close, tools: [
    { name: "calendar_list_events", description: "List events", schema: { type: "object", properties: { timeMin: {}, timeMax: {}, calendarId: {} } }, readOnly: true },
    { name: "calendar_create_event", description: "Create", schema: {}, readOnly: false },
    { name: "mail_search", description: "Search mail", schema: {}, readOnly: true },
  ] } } as unknown as CrewConnectorSession };
}

describe("reading a calendar", () => {
  it("finds meetings with a video link and the ones starting now", () => {
    const meetings = meetingsIn(events);
    expect(meetings.map((meeting) => meeting.title)).toEqual(["Weekly sync", "Customer call", "Standup"]);
    expect(meetings[1]!.link).toBe("https://teams.microsoft.com/l/meetup-join/123");
    expect(startingNow(meetings, [], NOW).map((meeting) => meeting.title)).toEqual(["Weekly sync"]);
    expect(startingNow(meetings, [meetings[0]!.key], NOW)).toEqual([]);
    expect(meetingsIn("Weekly sync at 3pm")).toEqual([]);
  });
  it("lists only read-only calendar tools and passes only the bounds a tool takes", () => {
    expect(calendarSources([connector(() => "").session])).toEqual([{ connectorId: "calendar", connectorName: "Calendar", tools: ["calendar_list_events"] }]);
    expect(Object.keys(pollArgs({ properties: { timeMin: {}, timeMax: {}, calendarId: {} } }, NOW))).toEqual(["timeMin", "timeMax"]);
    expect(pollArgs(undefined, NOW)).toEqual({});
  });
  it("keeps a saved feed within bounds and off without a chat", () => {
    expect(readFeed({ enabled: true, everyMinutes: 1 })).toMatchObject({ enabled: false, everyMinutes: 5 });
    expect(readFeed(null)).toEqual(EMPTY_FEED);
  });
});

describe("the poller", () => {
  function poller(feed: Partial<CalendarFeed>, answer: () => string, now = NOW) {
    let saved: CalendarFeed = { ...EMPTY_FEED, enabled: true, chat: { kind: "bot", id: "nova" }, connectorId: "calendar", connectorName: "Calendar", tool: "calendar_list_events", ...feed };
    const offered: CalendarMeeting[] = [];
    const fake = connector(answer);
    const instance = new CalendarPoller({ now: () => now, roster: () => roster, read: async () => saved, write: async (next) => { saved = next; },
      sessions: async () => [fake.session], offer: (meeting) => offered.push(meeting), changed: () => {} });
    return { instance, offered, fake, saved: () => saved };
  }
  it("asks once per starting meeting, reading only, and closes the connector", async () => {
    const { instance, offered, fake, saved } = poller({}, () => events);
    expect((await instance.tick()).map((meeting) => meeting.title)).toEqual(["Weekly sync"]);
    expect(offered.map((meeting) => meeting.title)).toEqual(["Weekly sync"]);
    expect(fake.call).toHaveBeenCalledWith("calendar_list_events", { timeMin: new Date(NOW - 600_000).toISOString(), timeMax: new Date(NOW + 900_000).toISOString() }, expect.anything(), expect.any(Function));
    expect(fake.close).toHaveBeenCalled();
    expect(saved()).toMatchObject({ lastPolledAt: NOW, problem: null });
    expect(await instance.tick(true)).toEqual([]);
    expect(offered).toHaveLength(1);
  });
  it("reads an answer the connector fenced as untrusted data", async () => {
    const { instance, offered } = poller({}, () => untrustedData("Calendar", events));
    expect((await instance.tick()).map((meeting) => meeting.title)).toEqual(["Weekly sync"]);
    expect(offered).toHaveLength(1);
  });
  it("waits for its interval, stays quiet when off, and records a problem instead of throwing", async () => {
    const due = poller({ lastPolledAt: NOW - 60_000 }, () => events);
    expect(await due.instance.tick()).toEqual([]);
    expect(due.fake.call).not.toHaveBeenCalled();
    const off = poller({ enabled: false }, () => events);
    expect(await off.instance.tick(true)).toEqual([]);
    const broken = poller({ tool: "calendar_create_event" }, () => events);
    await broken.instance.tick(true);
    expect(broken.saved().problem).toMatch(/no longer offers calendar_create_event/);
    expect(broken.offered).toEqual([]);
  });
});
