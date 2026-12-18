import { describe, expect, it, vi } from "vitest";
import type { RunEventBody } from "../../../../src/runner/protocol.js";
import type { Conversation, CrewChat, RunEvent, Turn } from "../../shared.js";
import { CrewSearch, fold, foldWithMap, snippetOf, toolLine } from "./search.js";

/** A run's events with seq and ts filled in: ts = base + seq. */
function run(id: string, base: number, bodies: RunEventBody[]): Turn {
  return { id, index: 0, events: bodies.map((body, index) => ({ seq: index + 1, ts: base + index + 1, ...body }) as RunEvent) };
}
const start = (prompt: string): RunEventBody => ({ type: "run_start", runId: "r", model: "m", prompt, attachments: [], restored: false });
const text = (delta: string): RunEventBody => ({ type: "text", delta });
const tool = (name: string, args: Record<string, unknown>): RunEventBody => ({ type: "tool_start", id: "t", name, args });
const end: RunEventBody = { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 1 };

function fixture(initial: Record<string, { updatedAt: number; turns: Turn[] }>) {
  const data = new Map(Object.entries(initial));
  const reads: string[] = [];
  const source = {
    conversations: (): Conversation[] => [...data].map(([id, entry]) => ({ id, title: `Title ${id}`, workspace: "/w", updatedAt: entry.updatedAt, runs: entry.turns.map((turn) => turn.id) })),
    history: vi.fn(async (id: string) => {
      reads.push(id);
      const entry = data.get(id);
      if (!entry) throw new Error("missing");
      if (id.startsWith("broken")) throw new Error("damaged");
      return structuredClone(entry.turns);
    }),
    chatFor: (id: string): CrewChat | null => ({ kind: "bot", id: `bot-${id}` }),
  };
  return { data, reads, source };
}

describe("folding", () => {
  it("ignores case and accents and maps back to the original", () => {
    expect(fold("Crème Brûlée")).toBe("creme brulee");
    const { folded, from } = foldWithMap("Ünïcode 😀 x");
    expect(folded).toBe("unicode 😀 x");
    expect(from[folded.indexOf("x")]).toBe("Ünïcode 😀 x".indexOf("x"));
  });

  it("writes a tool as its name and main argument", () => {
    expect(toolLine("read", { path: "src/a.ts", limit: 3 })).toBe("read src/a.ts");
    expect(toolLine("bash", { command: "ls -la\n  dist" })).toBe("bash ls -la dist");
    expect(toolLine("todo_write", { items: [] })).toBe("todo_write");
    expect(toolLine("custom", { other: "value" })).toBe("custom value");
  });
});

describe("snippets", () => {
  it("keeps 60 characters before and 90 after the match, with … where cut", () => {
    const body = `${"a".repeat(100)} needle ${"b".repeat(200)}`;
    const { snippet, match } = snippetOf(body, ["needle"]);
    expect(snippet.startsWith("…")).toBe(true);
    expect(snippet.endsWith("…")).toBe(true);
    expect(snippet.slice(match[0], match[1])).toBe("needle");
    expect(match[0]).toBe(61);
    expect(snippet.length).toBe(1 + 60 + 6 + 90 + 1);
  });

  it("does not cut short text and marks the earliest word", () => {
    const { snippet, match } = snippetOf("Hello Wörld and more", ["more", "world"]);
    expect(snippet).toBe("Hello Wörld and more");
    expect(snippet.slice(match[0], match[1])).toBe("Wörld");
  });
});

describe("CrewSearch", () => {
  it("indexes prompts, steering, answers split at tools, and tool activity", async () => {
    const { source } = fixture({ c1: { updatedAt: 10, turns: [run("r1", 1000, [
      start("/skill:review Please check the parser"),
      { type: "user_message", text: "also the lexer" },
      text("Looking at "), text("the parser now."),
      tool("read", { path: "src/parser.ts" }),
      text("The parser is fine."),
      end,
    ])] } });
    const search = new CrewSearch(source);
    await search.build();
    const all = search.search("parser").hits;
    expect(all.map((hit) => [hit.kind, hit.snippet])).toEqual([
      ["bot", "The parser is fine."],
      ["tool", "read src/parser.ts"],
      ["bot", "Looking at the parser now."],
      ["user", "Please check the parser"],
    ]);
    expect(all[0]).toMatchObject({ conversationId: "c1", runId: "r1", title: "Title c1", chat: { kind: "bot", id: "bot-c1" }, at: 1006 });
    expect(search.search("lexer").hits[0]!.kind).toBe("user");
    expect(search.search("skill").hits).toEqual([]);
  });

  it("needs every word, folds case and accents, and ignores short queries", async () => {
    const { source } = fixture({ c1: { updatedAt: 1, turns: [run("r1", 0, [start("Café menu for Friday"), start("menu only"), end])] } });
    const search = new CrewSearch(source);
    await search.build();
    expect(search.search("MENU cafe").hits.map((hit) => hit.snippet)).toEqual(["Café menu for Friday"]);
    expect(search.search("menu").hits).toHaveLength(2);
    expect(search.search("menu sunday").hits).toEqual([]);
    expect(search.search("m").hits).toEqual([]);
    expect(search.search("  ").hits).toEqual([]);
  });

  it("returns newest first across conversations, bounded by limit with more", async () => {
    const { source } = fixture({
      old: { updatedAt: 1, turns: [run("a", 100, [start("alpha one"), start("alpha two"), end])] },
      new: { updatedAt: 2, turns: [run("b", 500, [start("alpha three"), end])] },
    });
    const search = new CrewSearch(source);
    await search.build();
    expect(search.search("alpha").hits.map((hit) => hit.snippet)).toEqual(["alpha three", "alpha two", "alpha one"]);
    const limited = search.search("alpha", { limit: 2 });
    expect(limited.hits).toHaveLength(2);
    expect(limited.more).toBe(true);
    expect(search.search("alpha", { limit: 0 }).hits).toHaveLength(1);
    expect(search.search("alpha", { conversationId: "old" }).hits.map((hit) => hit.conversationId)).toEqual(["old", "old"]);
    expect(search.search("alpha", { conversationId: "none" }).hits).toEqual([]);
  });

  it("caps the limit at 100 and defaults to 40", async () => {
    const bodies = Array.from({ length: 150 }, (_, index) => start(`item ${index}`));
    const { source } = fixture({ c: { updatedAt: 1, turns: [run("r", 0, [...bodies, end])] } });
    const search = new CrewSearch(source);
    await search.build();
    expect(search.search("item").hits).toHaveLength(40);
    expect(search.search("item", { limit: 500 }).hits).toHaveLength(100);
    expect(search.search("item", { limit: 500 }).more).toBe(true);
  });

  it("skips a damaged conversation and indexes the rest", async () => {
    const { source } = fixture({
      broken: { updatedAt: 5, turns: [] },
      good: { updatedAt: 1, turns: [run("r", 0, [start("still here"), end])] },
    });
    const search = new CrewSearch(source);
    await expect(search.build()).resolves.toBeUndefined();
    expect(search.search("still").hits).toHaveLength(1);
    await expect(search.refresh("broken")).resolves.toBeUndefined();
  });

  it("refreshes only new events of unfinished runs", async () => {
    const { data, source } = fixture({ c: { updatedAt: 1, turns: [
      run("done", 0, [start("first question"), text("first answer"), end]),
      run("live", 100, [start("second question"), text("partial ans")]),
    ] } });
    const search = new CrewSearch(source);
    await search.build();
    expect(search.search("partial").hits.map((hit) => hit.snippet)).toEqual(["partial ans"]);
    const turns = data.get("c")!.turns;
    // A finished run is never read again: this edit stays invisible.
    (turns[0]!.events[1] as { delta: string }).delta = "rewritten";
    // The live run grows: the answer continues, then a tool and the end.
    turns[1] = run("live", 100, [start("second question"), text("partial ans"), text("wer complete"), tool("bash", { command: "make test" }), end]);
    await search.refresh("c");
    expect(search.search("rewritten").hits).toEqual([]);
    expect(search.search("first answer").hits).toHaveLength(1);
    expect(search.search("answer complete").hits.map((hit) => hit.snippet)).toEqual(["partial answer complete"]);
    expect(search.search("second question").hits).toHaveLength(1);
    expect(search.search("make test").hits[0]!.kind).toBe("tool");
    expect(search.size().messages).toBe(5);
  });

  it("drops runs that left the conversation and forgets a conversation", async () => {
    const { data, source } = fixture({ c: { updatedAt: 1, turns: [run("a", 0, [start("keep me"), end]), run("b", 10, [start("drop me"), end])] } });
    const search = new CrewSearch(source);
    await search.build();
    data.get("c")!.turns.pop();
    await search.refresh("c");
    expect(search.search("drop").hits).toEqual([]);
    search.forget("c");
    expect(search.search("keep").hits).toEqual([]);
    expect(search.size()).toEqual({ conversations: 0, messages: 0, chars: 0 });
  });

  it("drops a read that was in flight when the conversation was forgotten", async () => {
    const { source } = fixture({ c: { updatedAt: 1, turns: [run("a", 0, [start("late"), end])] } });
    const search = new CrewSearch(source);
    const pending = search.refresh("c");
    search.forget("c");
    await pending;
    expect(search.search("late").hits).toEqual([]);
  });

  it("keeps within the bounds by dropping the oldest conversations", async () => {
    const { source, reads } = fixture({
      a: { updatedAt: 1, turns: [run("a", 0, [start("word a1"), start("word a2"), end])] },
      b: { updatedAt: 2, turns: [run("b", 10, [start("word b1"), start("word b2"), end])] },
      c: { updatedAt: 3, turns: [run("c", 20, [start("word c1"), start("word c2"), end])] },
    });
    const search = new CrewSearch(source, { maxMessages: 4 });
    await search.build();
    expect(search.size().messages).toBeLessThanOrEqual(4);
    expect(new Set(search.search("word").hits.map((hit) => hit.conversationId))).toEqual(new Set(["b", "c"]));
    expect(reads).toContain("c");
  });

  it("trims the refreshed conversation itself when it alone is too big", async () => {
    const { data, source } = fixture({ big: { updatedAt: 1, turns: [run("r", 0, [start("x one")])] } });
    const search = new CrewSearch(source, { maxChars: 20 });
    await search.build();
    data.get("big")!.turns[0] = run("r", 0, [start("x one"), start("x two"), start("x three"), start("x four"), end]);
    await search.refresh("big");
    expect(search.size().chars).toBeLessThanOrEqual(20);
    expect(search.search("x").hits).toEqual([]);
    expect(search.search("four").hits).toHaveLength(1);
    expect(search.search("one").hits).toEqual([]);
  });

  it("stops reading older conversations once the bounds drop messages", async () => {
    const conversations = Object.fromEntries(Array.from({ length: 30 }, (_, index) => [`c${index}`,
      { updatedAt: index, turns: [run(`r${index}`, index * 10, [start(`note ${index}`), end])] }]));
    const { source, reads } = fixture(conversations);
    const search = new CrewSearch(source, { maxMessages: 3 });
    await search.build();
    expect(search.search("note").hits.map((hit) => hit.snippet)).toEqual(["note 29", "note 28", "note 27"]);
    expect(reads.length).toBeLessThan(30);
  });
});
