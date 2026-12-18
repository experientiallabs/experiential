import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { crewAgentName, type CrewBot, type CrewChannel, type CrewHold } from "../../shared.js";
import type { CrewHolding } from "../crew.js";
import { ID } from "../crew-roster.js";
import { writeJson } from "../storage.js";

/** Messages remembered for a stopped member, and the most text kept of each. */
export const MAX_HELD_MESSAGES = 20;
export const MAX_HELD_CHARS = 1000;
/** A stop word holds the members named within this many words of it. */
export const STOP_WINDOW = 2;
const STOP_WORDS = new Set(["stop", "halt", "pause", "hold", "wait", "freeze", "quiet", "stopp", "stoppe", "stoppen", "arrête", "arrete", "arrêtez", "para", "pare", "basta", "halte", "fermati", "停", "止まれ"]);
const RESUME_WORDS = new Set(["resume", "continue", "unpause", "weiter", "reprends", "continua", "sigue"]);
const EVERYONE = new Set(["everyone", "all", "everybody", "channel", "here"]);

export interface HoldDirective { hold: string[] | "all"; release: string[] | "all" }

/**
 * What a channel message says about stopping members. A stop word within two words of @names holds
 * those members (with @everyone: all); @names without a stop word release them; "resume" (alone or
 * with all, everyone or please) or a bare @everyone releases everyone.
 */
export function holdDirective(prompt: string, members: readonly Pick<CrewBot, "id" | "name">[]): HoldDirective {
  const words = prompt.normalize("NFKC").toLowerCase().split(/\s+/).map((word) => word.replace(/^[^\p{L}\p{N}@]+|[^\p{L}\p{N}-]+$/gu, "")).filter(Boolean);
  const byName = new Map(members.map((bot) => [crewAgentName(bot), bot.id]));
  const mentions: { at: number; ids: string[] | "all" }[] = [];
  words.forEach((word, at) => {
    if (!word.startsWith("@")) return;
    const name = word.slice(1);
    if (EVERYONE.has(name)) mentions.push({ at, ids: "all" });
    else if (byName.has(name)) mentions.push({ at, ids: [byName.get(name)!] });
  });
  const stops = words.flatMap((word, at) => STOP_WORDS.has(word) ? [at] : []);
  // Names listed together ("@nova and @orin", "@nova, @orin") are one group: a stop word near the group holds all of it.
  const groups: { from: number; to: number; ids: (string[] | "all")[] }[] = [];
  for (const mention of mentions) {
    const last = groups.at(-1);
    const between = last ? words.slice(last.to + 1, mention.at) : [];
    if (last && between.every((word) => ["and", "or", "&", "und", "et", "y"].includes(word))) { last.to = mention.at; last.ids.push(mention.ids); }
    else groups.push({ from: mention.at, to: mention.at, ids: [mention.ids] });
  }
  const hold: string[] = [], release: string[] = [];
  let holdAll = false, releaseAll = false;
  for (const group of groups) {
    const near = stops.some((at) => at >= group.from - STOP_WINDOW && at <= group.to + STOP_WINDOW);
    for (const ids of group.ids) {
      if (ids === "all") { if (near) holdAll = true; else releaseAll = true; }
      else (near ? hold : release).push(...ids);
    }
  }
  // "resume", "resume all", "resume everyone please": a message that is only a resume word releases everyone.
  if (!mentions.length && words.length <= 3 && words.some((word) => RESUME_WORDS.has(word)) && words.every((word) => RESUME_WORDS.has(word) || EVERYONE.has(word) || word === "please")) releaseAll = true;
  return { hold: holdAll ? "all" : [...new Set(hold)], release: releaseAll ? "all" : [...new Set(release)] };
}

type Held = Record<string, Record<string, { since: number; messages: string[] }>>;

/** Members of channels the user stopped, with the messages they missed. Saved, so a restart keeps them. */
export class CrewHolds implements CrewHolding {
  private holds: Held = {};
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly root: string, private readonly changed: (channelId: string) => void = () => {}) {}

  async load(): Promise<void> {
    try {
      const saved = JSON.parse(await readFile(join(this.root, "holds.json"), "utf8")) as Held;
      for (const [channel, members] of Object.entries(saved ?? {})) {
        if (!ID.test(channel) || !members || typeof members !== "object") continue;
        for (const [bot, entry] of Object.entries(members)) {
          if (!ID.test(bot) || !Number.isFinite(entry?.since) || !Array.isArray(entry.messages)) continue;
          (this.holds[channel] ??= {})[bot] = { since: entry.since, messages: entry.messages.filter((text) => typeof text === "string").slice(-MAX_HELD_MESSAGES) };
        }
      }
    } catch { /* Nobody is stopped. */ }
  }
  private save(channelId: string): void {
    const snapshot = structuredClone(this.holds);
    this.writing = this.writing.then(() => writeJson(join(this.root, "holds.json"), snapshot)).catch(() => {});
    this.changed(channelId);
  }

  /** Resolves when every change so far is on disk. */
  saved(): Promise<unknown> { return this.writing; }

  list(channelId: string): CrewHold[] {
    return Object.entries(this.holds[channelId] ?? {}).map(([botId, entry]) => ({ botId, since: entry.since, messages: [...entry.messages] }));
  }
  held(channelId: string): ReadonlySet<string> { return new Set(Object.keys(this.holds[channelId] ?? {})); }

  set(channelId: string, botId: string, held: boolean): void {
    if (!ID.test(channelId) || !ID.test(botId) || typeof held !== "boolean") throw new Error("Invalid hold.");
    const members = this.holds[channelId] ??= {};
    if (held && !members[botId]) members[botId] = { since: Date.now(), messages: [] };
    // A release keeps the missed messages until the member's next turn reads them.
    if (!held && members[botId]) (this.released[channelId] ??= {})[botId] = members[botId]!.messages;
    if (!held) delete members[botId];
    if (!Object.keys(members).length) delete this.holds[channelId];
    this.save(channelId);
  }
  /** Messages of released members, waiting for their next turn. */
  private released: Record<string, Record<string, string[]>> = {};

  directive(channel: CrewChannel, members: readonly CrewBot[], prompt: string): void {
    const { hold, release } = holdDirective(prompt, members);
    const ids = members.map((bot) => bot.id);
    const before = JSON.stringify(this.holds[channel.id] ?? {});
    for (const id of release === "all" ? ids : release) if (this.holds[channel.id]?.[id]) this.set(channel.id, id, false);
    for (const id of hold === "all" ? ids : hold) if (!this.holds[channel.id]?.[id]) this.set(channel.id, id, true);
    // Every other message is remembered for the members still stopped.
    const stopped = hold === "all" ? [] : hold;
    for (const [id, entry] of Object.entries(this.holds[channel.id] ?? {})) {
      if (stopped.includes(id)) continue;
      entry.messages = [...entry.messages, prompt.slice(0, MAX_HELD_CHARS)].slice(-MAX_HELD_MESSAGES);
    }
    if (before !== JSON.stringify(this.holds[channel.id] ?? {})) this.save(channel.id);
  }

  replay(channelId: string, botId: string): string | null {
    const messages = this.released[channelId]?.[botId];
    if (!messages) return null;
    delete this.released[channelId]![botId];
    if (!messages.length) return null;
    return ["You were stopped (held) by the user in this channel and are back now. These messages were sent while you were stopped:", ...messages.map((text) => `- ${text}`)].join("\n");
  }

  forget(channelId: string): void {
    delete this.holds[channelId];
    delete this.released[channelId];
    this.save(channelId);
  }
}
