/** Shared fakes for the automations unit tests. */
import { vi } from "vitest";
import type { Conversation, CrewBot, CrewRoster } from "../../../shared.js";
import type { EngineHost } from "./engine.js";
import type { JsonFiles } from "./store.js";
import { botFields } from "../../../crew-bot.fixture.js";

export function memoryFiles(seed: Record<string, unknown> = {}): JsonFiles & { data: Record<string, unknown> } {
  const data: Record<string, unknown> = structuredClone(seed);
  return {
    data,
    readJson: async <T>(file: string, fallback: T) => (file in data ? structuredClone(data[file]) as T : fallback),
    writeJson: async (file, value) => { data[file] = structuredClone(value); },
  };
}

export function bot(name: string, id = `00000000-0000-4000-8000-${String(name.length).padStart(12, "0")}`): CrewBot {
  return { id, name, role: "", personality: "", model: "experiential-large", color: "blue", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId: `conv-${name}`, createdAt: 0, ...botFields(), extensions: {} };
}

/** A host whose sends start a fake run each; `finish` ends one. */
export function fakeHost(roster: CrewRoster, start = Date.parse("2026-12-17T08:00:00Z")) {
  let now = start, runs = 0;
  const busy = new Set<string>();
  const sent: { conversationId: string; runId: string; prompt: string }[] = [];
  const host: EngineHost & { advance(ms: number): void; sent: typeof sent; busy: Set<string>; stopped: string[] } = {
    now: () => now,
    advance: (ms) => { now += ms; },
    roster: () => roster,
    sent, busy, stopped: [],
    send: vi.fn(async (chat, prompt) => {
      const record = chat.kind === "bot" ? roster.bots.find((entry) => entry.id === chat.id)! : roster.channels.find((entry) => entry.id === chat.id)!;
      if (busy.has(record.conversationId)) throw new Error("This conversation is already working. Stop it before sending another message.");
      busy.add(record.conversationId);
      const runId = `run-${++runs}`;
      sent.push({ conversationId: record.conversationId, runId, prompt });
      return { id: record.conversationId, runs: [runId] } as unknown as Conversation;
    }),
    stop: vi.fn(async (id: string) => { host.stopped.push(id); }),
    working: (id) => busy.has(id),
    changed: vi.fn(),
    report: vi.fn(),
    notify: vi.fn(),
    keepAwake: vi.fn(),
  };
  return host;
}
