import type { CrewRoster, Turn } from "../../shared.js";
import { ROWS_FEATURE, rowText, type RowLine, type RowsApi } from "../../crew-rows.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/**
 * Rows: each conversation's last line and its unread reply, for the sidebar's bot and thread rows
 * and the Threads tab. Kept in `lines.json`, updated when a run ends and filled in once at start for
 * conversations it has not seen; a conversation that leaves the roster drops out.
 */
const FILE = "lines.json";
/** At start, at most this many unseen conversations are read for their last line. */
const BACKFILL_MAX = 200;

type Lines = Record<string, RowLine>;
const state = new WeakMap<CrewFeatureContext, { lines: Lines; loaded: Promise<void>; writing: Promise<unknown> }>();

/** The last line of a conversation's history: the newest reply, else the newest message the person sent. */
export function lastLine(turns: readonly Turn[]): Omit<RowLine, "unread"> | null {
  for (const turn of [...turns].reverse()) {
    const start = turn.events.find((event) => event.type === "run_start");
    const at = start?.ts ?? turn.events[0]?.ts ?? 0;
    const reply = rowText(turn.events.flatMap((event) => event.type === "text" ? [event.delta] : []).join(""));
    if (reply) return { from: "bot", text: reply, at };
    const prompt = start?.type === "run_start" ? rowText(start.prompt) : "";
    if (prompt) return { from: "you", text: prompt, at };
  }
  return null;
}

/** Every conversation a row stands for: each bot's main conversation and threads, each channel's. */
export function rowConversations(roster: CrewRoster): string[] {
  return [...roster.bots.flatMap((bot) => [bot.conversationId, ...bot.threads]), ...roster.channels.map((channel) => channel.conversationId)];
}

function stateOf(ctx: CrewFeatureContext) {
  let entry = state.get(ctx);
  if (!entry) {
    const created = { lines: {} as Lines, loaded: Promise.resolve(), writing: Promise.resolve() as Promise<unknown> };
    created.loaded = ctx.readJson<Lines>(FILE, {}).then((saved) => { created.lines = saved && typeof saved === "object" ? saved : {}; }, () => {});
    state.set(ctx, created);
    entry = created;
  }
  return entry;
}

function save(ctx: CrewFeatureContext): void {
  const entry = stateOf(ctx);
  const known = new Set(rowConversations(ctx.roster()));
  for (const id of Object.keys(entry.lines)) if (!known.has(id)) delete entry.lines[id];
  const snapshot = structuredClone(entry.lines);
  entry.writing = entry.writing.then(() => ctx.writeJson(FILE, snapshot)).catch(() => {});
  ctx.emit("changed");
}

async function refresh(ctx: CrewFeatureContext, conversationId: string, unread: boolean): Promise<void> {
  const entry = stateOf(ctx);
  await entry.loaded;
  const line = lastLine(await ctx.history(conversationId).catch(() => []));
  if (!line) return;
  entry.lines[conversationId] = { ...line, unread: unread || (entry.lines[conversationId]?.unread ?? false) };
  save(ctx);
}

export const rows = defineCrewFeature<RowsApi>({
  id: ROWS_FEATURE,
  title: "Rows",
  handlers: {
    lines: async (ctx) => { const entry = stateOf(ctx); await entry.loaded; return structuredClone(entry.lines); },
    read: async (ctx, ids) => {
      if (!Array.isArray(ids) || ids.some((id) => typeof id !== "string")) throw new Error("Invalid conversations.");
      const entry = stateOf(ctx);
      await entry.loaded;
      let changed = false;
      for (const id of ids as string[]) if (entry.lines[id]?.unread) { entry.lines[id]!.unread = false; changed = true; }
      if (changed) save(ctx);
    },
  },
  // A reply is unread until its conversation is opened; the person's own message never is.
  onRunEnd: (run, ctx) => refresh(ctx, run.conversationId, true),
  onRunStart: (run, ctx) => refresh(ctx, run.conversationId, false),
  async onReady(ctx) {
    const entry = stateOf(ctx);
    await entry.loaded;
    const missing = rowConversations(ctx.roster()).filter((id) => !entry.lines[id]).slice(0, BACKFILL_MAX);
    // Read in the background: the window opens on the roles until the lines arrive.
    void (async () => {
      let found = false;
      for (const id of missing) {
        const line = lastLine(await ctx.history(id).catch(() => []));
        if (line && !entry.lines[id]) { entry.lines[id] = { ...line, unread: false }; found = true; }
      }
      if (found) save(ctx);
    })();
  },
});
