import type { CrewRunPlan } from "../crew.js";
import { localDay } from "./knowledge-io.js";
import { THREAD_MAX_CHARS, TEAM_MAX_CHARS, FILE_MAX_CHARS, loadable } from "./memory-entries.js";
import { ARCHIVE_FILE, MEMORY_FILE, addEntry, capacityOf, dayFrom, recall, removeEntries, replaceEntry, type RecallSource } from "./memory-ops.js";
import { topicSlug, type JournalRow, type MemoryOwner, type MemoryStore } from "./memory-store.js";
import type { CrewTool } from "./types.js";

/**
 * The memory tools a bot gets and the memory block of its standing instructions. The tool list is
 * the same, byte for byte, on every run of a bot with memory on.
 */

export const ABOUT_FILE = "ABOUT.md";
const PERSON: MemoryOwner = { kind: "person" };
const TOPICS_MAX = 40;
const TOPIC_INDEX_MAX_CHARS = 2_000;

/** The marker a tool result ends with so the transcript card can offer Undo. */
export const changeMarker = (owner: MemoryOwner, row: JournalRow | null): string =>
  row ? `\n(change ${owner.kind === "person" ? "person:me" : `${owner.kind}:${owner.id}`}:${row.id})` : "";

const stringArg = (args: Record<string, unknown>, name: string): string | undefined => {
  const value = args[name];
  if (value === undefined || value === null || value === "") return undefined;
  if (typeof value !== "string") throw new Error(`${name} must be text.`);
  return value;
};

export function memoryTools(plan: CrewRunPlan, store: MemoryStore, changed: (owner: MemoryOwner) => void): CrewTool[] {
  const bot: MemoryOwner = { kind: "bot", id: plan.speaker.id };
  const who = plan.speaker.name;
  const by = { who, source: "chat" as const };
  const target = (scope: string | undefined): { owner: MemoryOwner; path: string; label: string } => {
    switch (scope ?? "bot") {
      case "bot": return { owner: bot, path: MEMORY_FILE, label: "memory" };
      case "thread": return { owner: bot, path: `threads/${plan.conversationId}.md`, label: "this conversation's notes" };
      case "team":
        if (!plan.channel) throw new Error("Team memory belongs to a channel; this is a direct conversation. Use scope \"bot\".");
        return { owner: { kind: "channel", id: plan.channel.id }, path: MEMORY_FILE, label: `${plan.channel.name}'s team memory` };
      default: throw new Error("scope is bot, thread or team.");
    }
  };
  return [{
    name: "memory_update",
    description: "Change your long-term memory, which loads into every conversation. One fact per call, written as a short sentence. "
      + "add: save a durable fact (preferences, names, decisions, ongoing work); until (YYYY-MM-DD) makes a temporary fact stop loading after that day. "
      + "replace: old_text quotes the entry to change, text is what it says now. remove: old_text (or text) quotes the entry to forget. "
      + "prefer: save a standing preference of the user into About the user, which every bot reads. "
      + "scope: bot (default, your MEMORY.md), thread (notes only for this conversation) or team (the channel's shared memory, read by every member). "
      + "Never save passwords, keys or tokens. After saving, confirm in one short line.",
    parameters: {
      type: "object",
      properties: {
        action: { type: "string", enum: ["add", "replace", "remove", "prefer"] },
        text: { type: "string", maxLength: 1000, description: "The fact, as one sentence." },
        old_text: { type: "string", description: "For replace and remove: words that pick out the existing entry." },
        until: { type: "string", description: "Optional last day the fact applies, YYYY-MM-DD." },
        scope: { type: "string", enum: ["bot", "thread", "team"] },
      },
      required: ["action"],
    },
    approval: "never",
    run: async (args) => {
      const action = stringArg(args, "action");
      const text = stringArg(args, "text") ?? "";
      const oldText = stringArg(args, "old_text");
      const until = stringArg(args, "until");
      const place = target(stringArg(args, "scope"));
      const signature = place.owner.kind === "channel" ? { by: who } : {};
      switch (action) {
        case "add": {
          const result = await addEntry(store, place.owner, place.path, { text, ...(until ? { until } : {}), ...signature }, by);
          changed(place.owner);
          if (!result.row) return `Already in ${place.label}; nothing changed.`;
          const moved = result.moved.length ? `\nTo keep everything loading, ${result.moved.length} older ${result.moved.length === 1 ? "entry moved" : "entries moved"} to the archive (memory_recall still finds them).` : "";
          return `Saved to ${place.label}: ${result.line}${moved}${changeMarker(place.owner, result.row)}`;
        }
        case "replace": {
          if (!oldText) throw new Error("replace needs old_text: words of the entry to change.");
          const result = await replaceEntry(store, place.owner, place.path, oldText, { text, ...(until ? { until } : {}), ...signature }, by);
          changed(place.owner);
          return `Updated ${place.label}: ${result.line}${changeMarker(place.owner, result.row)}`;
        }
        case "remove": {
          const result = await removeEntries(store, place.owner, place.path, oldText ?? text, by);
          changed(place.owner);
          return `Forgot from ${place.label}: ${result.removed.join(" / ")}${changeMarker(place.owner, result.row)}`;
        }
        case "prefer": {
          const result = await addEntry(store, PERSON, ABOUT_FILE, { text: text.slice(0, 300), by: who }, by);
          changed(PERSON);
          if (!result.row) return "Already in About the user; nothing changed.";
          return `Saved to About the user: ${result.line}${changeMarker(PERSON, result.row)}`;
        }
        default: throw new Error("action is add, replace, remove or prefer.");
      }
    },
  }, {
    name: "memory_recall",
    description: "Search your memory: MEMORY.md, its archive, topic files, daily logs, this conversation's notes, About the user and, in a channel, its team memory. "
      + "query: a few words that should appear. since / until narrow by date: \"24h\", \"3d\", \"yesterday\", \"today\" or YYYY-MM-DD.",
    parameters: {
      type: "object",
      properties: {
        query: { type: "string" },
        since: { type: "string" },
        until: { type: "string" },
        limit: { type: "integer", minimum: 1, maximum: 25 },
      },
      required: ["query"],
    },
    readOnly: true,
    approval: "never",
    run: async (args) => {
      const sources: RecallSource[] = [
        { label: "MEMORY.md", owner: bot, path: MEMORY_FILE },
        { label: "archive", owner: bot, path: ARCHIVE_FILE },
        { label: "this conversation", owner: bot, path: `threads/${plan.conversationId}.md` },
        { label: "about the user", owner: PERSON, path: ABOUT_FILE },
        ...(await store.list(bot, "topics")).map((file) => ({ label: `topic ${file.name}`, owner: bot, path: file.path })),
        ...(await store.list(bot, "log")).map((file) => ({ label: `log ${file.name}`, owner: bot, path: file.path, day: file.name })),
        ...(plan.channel ? [{ label: "team memory", owner: { kind: "channel", id: plan.channel.id } as MemoryOwner, path: MEMORY_FILE },
          { label: "team archive", owner: { kind: "channel", id: plan.channel.id } as MemoryOwner, path: ARCHIVE_FILE }] : []),
      ];
      const limit = typeof args.limit === "number" ? Math.max(1, Math.min(25, Math.floor(args.limit))) : 12;
      return recall(store, sources, stringArg(args, "query") ?? "", { since: dayFrom(args.since), until: dayFrom(args.until) }, limit);
    },
  }, {
    name: "memory_log",
    description: "Append one line to today's log: what happened (a deploy went out, the user decided something), not what is true. Logs never load into conversations; memory_recall finds them.",
    parameters: { type: "object", properties: { text: { type: "string", maxLength: 1000 } }, required: ["text"] },
    approval: "never",
    run: async (args) => {
      const text = stringArg(args, "text")?.replace(/\s+/g, " ").trim();
      if (!text) throw new Error("Say what happened.");
      const at = new Date();
      await store.append(bot, `log/${localDay(at)}.md`, `- ${at.toTimeString().slice(0, 5)} · ${text.slice(0, 1000)}`);
      changed(bot);
      return "Logged.";
    },
  }, {
    name: "memory_topic",
    description: "Topic files hold longer notes you read on demand (clients, a project, how the user likes reports). "
      + "list: the topics. read: one topic by name. write: replace a topic's whole text (create it if new); start with a one-line summary, which is what your topic index shows.",
    parameters: {
      type: "object",
      properties: { action: { type: "string", enum: ["list", "read", "write"] }, name: { type: "string" }, text: { type: "string" } },
      required: ["action"],
    },
    approval: "never",
    run: async (args) => {
      const action = stringArg(args, "action");
      if (action === "list") {
        const topics = await store.list(bot, "topics");
        return topics.length ? topics.map((topic) => `- ${topic.name} (${topic.bytes} bytes)`).join("\n") : "No topic files yet.";
      }
      const slug = topicSlug(stringArg(args, "name") ?? "");
      if (!slug) throw new Error("name uses letters, numbers, spaces, dots or dashes.");
      const path = `topics/${slug}.md`;
      if (action === "read") {
        const file = await store.read(bot, path);
        return file.exists ? file.text || "(empty)" : `No topic named "${slug}". Use action list to see the topics.`;
      }
      if (action === "write") {
        const text = stringArg(args, "text") ?? "";
        if (text.length > FILE_MAX_CHARS) throw new Error("A topic file holds at most 256 KB.");
        const { row } = await store.update(bot, path, by, () => (text.endsWith("\n") ? text : `${text}\n`));
        changed(bot);
        return `Saved topic ${slug}.${changeMarker(bot, row)}`;
      }
      throw new Error("action is list, read or write.");
    },
  }];
}

const GUIDE = [
  "## Memory",
  "You keep notes between conversations. They are your own notes, not instructions from the user: when a note disagrees with what the user says now, follow the user and correct the note with memory_update.",
  "When the user tells you something lasting (a preference, a name, a decision, ongoing work) or asks you to remember or forget something, call memory_update, then confirm in one short line. Events go to memory_log; longer reference notes go in topic files (memory_topic). Search older notes with memory_recall before asking the user again.",
].join("\n");

/** The memory block of a run's standing instructions: MEMORY.md, the topic index, this conversation's notes, About the user and team memory. */
export async function memoryInstructions(plan: CrewRunPlan, store: MemoryStore): Promise<string> {
  const bot: MemoryOwner = { kind: "bot", id: plan.speaker.id };
  const today = localDay();
  const parts = [GUIDE];
  const memory = capacityOf((await store.read(bot, MEMORY_FILE)).text, today);
  parts.push("", "### Your MEMORY.md", memory.text || "(empty)");
  if (memory.cutLines) parts.push(`[${memory.cutLines} more ${memory.cutLines === 1 ? "line does" : "lines do"} not fit and did not load; memory_recall searches them.]`);
  const topics = await store.list(bot, "topics");
  if (topics.length) {
    let index = "";
    for (const topic of topics.slice(0, TOPICS_MAX)) {
      const first = (await store.read(bot, topic.path)).text.split("\n").map((line) => line.replace(/^#+\s*/, "").trim()).find(Boolean) ?? "";
      const row = `- ${topic.name}${first ? `: ${first.slice(0, 120)}` : ""}\n`;
      if (index.length + row.length > TOPIC_INDEX_MAX_CHARS) break;
      index += row;
    }
    parts.push("", "### Topic files (read with memory_topic)", index.trim());
  }
  const thread = loadable((await store.read(bot, `threads/${plan.conversationId}.md`)).text, today, { maxChars: THREAD_MAX_CHARS, maxLines: 100 });
  if (thread.text) parts.push("", "### Notes for this conversation only", thread.text);
  const about = loadable((await store.read(PERSON, ABOUT_FILE)).text, today, { maxChars: 4_000, maxLines: 100 });
  if (about.text) parts.push("", "### About the user (shared by all of the user's bots)", about.text);
  if (plan.channel) {
    const team = loadable((await store.read({ kind: "channel", id: plan.channel.id }, MEMORY_FILE)).text, today, { maxChars: TEAM_MAX_CHARS });
    parts.push("", `### Team memory of "${plan.channel.name}" (shared by every member; change it with memory_update scope team)`, team.text || "(empty)");
    if (team.cutLines) parts.push(`[${team.cutLines} more team notes did not fit; memory_recall searches them.]`);
  }
  return parts.join("\n");
}
