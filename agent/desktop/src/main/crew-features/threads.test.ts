import { describe, expect, it, vi } from "vitest";
import type { Conversation, CrewBot, CrewChat, CrewRoster, DesktopModel } from "../../shared.js";
import { SWARM_PART_CHARS, swarmPrompt, threads } from "./threads.js";
import { testServices, type CrewAppServices } from "./services.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";
import { textOf } from "./context.fixture.js";

const bot = (extra: Partial<CrewBot> = {}): CrewBot => ({
  id: "b1", name: "Nova", role: "", personality: "", model: "alias-large", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false,
  unread: false, paused: false, archivedAt: null, conversationId: "main", threads: ["t1", "t2"], createdAt: 0, extensions: {}, folders: [], threadMeta: {},
  settings: {} as CrewBot["settings"], ...extra,
});

function setup(options: { roster?: CrewRoster; conversationId?: string; chat?: CrewChat; models?: DesktopModel[] } = {}) {
  const roster = options.roster ?? { bots: [bot()], channels: [] };
  let next = 0;
  const answers = new Map<string, { status: string; text: string }>();
  const app: CrewAppServices = testServices({
    searchMessages: vi.fn(),
    renameConversation: vi.fn(async () => {}),
    setMainThread: vi.fn(async () => {}),
    newThread: vi.fn(async (botId: string) => ({ kind: "bot" as const, id: botId, thread: `new-${++next}` })),
    waitForRun: vi.fn(async (conversationId: string) => answers.get(conversationId) ?? { status: "complete", text: `answer of ${conversationId}` }),
    models: vi.fn(async () => options.models ?? []),
    postInbox: vi.fn(async (item) => ({ ...item, id: "i1", at: 0, read: false, done: false })),
  });
  const send = vi.fn(async () => ({} as Conversation));
  const emit = vi.fn();
  const files = new Map<string, unknown>();
  const readJson = vi.fn(async (file: string, fallback: unknown) => files.get(file) ?? fallback);
  const writeJson = vi.fn(async (file: string, value: unknown) => { files.set(file, value); });
  const ctx = { id: "threads", roster: () => roster, chatFor: (id: string) => id === "t1" ? { kind: "bot", id: "b1", thread: "t1" } : null, send, app, emit, readJson, writeJson } as unknown as CrewFeatureContext;
  const plan: CrewRunPlan = { chat: options.chat ?? { kind: "bot", id: "b1", thread: "t1" }, conversationId: options.conversationId ?? "t1", prompt: "", speaker: roster.bots[0] ?? bot(), teammates: [] };
  const tools = threads.tools!(plan, ctx);
  const tool = (name: string): CrewTool => tools.find((entry) => entry.name === name)!;
  const run = (name: string, args: Record<string, unknown> = {}, signal = new AbortController().signal) => Promise.resolve(tool(name).run(args, { plan, signal }));
  /** Runs a swarm call and answers its plan card the way the person does. */
  const swarm = async (args: Record<string, unknown>, decision: Record<string, unknown> = { run: true }, signal = new AbortController().signal) => {
    const result = run("swarm", args, signal);
    await vi.waitFor(() => expect(emit.mock.calls.some(([name, payload]) => name === "swarm-plan" && (payload as { open: boolean }).open)).toBe(true));
    const [, opened] = emit.mock.calls.findLast(([name, payload]) => name === "swarm-plan" && (payload as { open: boolean }).open)!;
    emit.mockClear();
    await threads.handlers!.decide!(ctx, (opened as { id: string }).id, decision);
    return result;
  };
  return { app, send, tools, tool, run, answers, ctx, plan, emit, swarm, files };
}

describe("threads feature", () => {
  it("offers channels only list_models and message_person", () => {
    const { tools } = setup({ chat: { kind: "channel", id: "c1" }, conversationId: "c1-conv" });
    expect(tools.map((entry) => entry.name)).toEqual(["list_models", "message_person", "show_draft"]);
  });

  it("renames the thread the bot is in and validates the title", async () => {
    const { app, run } = setup();
    expect(await run("rename_thread", { title: "  Acme:   carousel  " })).toBe('Renamed this thread to "Acme: carousel".');
    expect(app.renameConversation).toHaveBeenCalledWith("t1", "Acme: carousel");
    await expect(run("rename_thread", { title: "" })).rejects.toThrow(/empty/);
    await expect(run("rename_thread", { title: "x".repeat(81) })).rejects.toThrow(/longer than 80/);
    await expect(run("rename_thread", { title: 3 })).rejects.toThrow(/text/);
  });

  it("sets this or another of the bot's threads as main and refuses others", async () => {
    const { app, run } = setup();
    expect(await run("set_main_thread")).toBe("This thread is now your main thread.");
    expect(app.setMainThread).toHaveBeenLastCalledWith({ kind: "bot", id: "b1", thread: "t1" });
    await run("set_main_thread", { thread_id: "t2" });
    expect(app.setMainThread).toHaveBeenLastCalledWith({ kind: "bot", id: "b1", thread: "t2" });
    expect(await run("set_main_thread", { thread_id: "main" })).toMatch(/already/);
    await expect(run("set_main_thread", { thread_id: "elsewhere" })).rejects.toThrow(/not one of your threads/);
    expect(await run("set_main_thread", { clear: true })).toMatch(/always has a main thread/);
  });

  it("lists the bot's threads with main and this thread marked", async () => {
    const { run } = setup();
    expect(await run("list_threads")).toBe("main (main)\nt1 (this thread)\nt2");
  });

  it("swarms one new thread per item and merges the answers under headings", async () => {
    const { app, send, answers, emit, swarm } = setup();
    answers.set("new-2", { status: "error", text: "y".repeat(SWARM_PART_CHARS + 100) });
    const merged = await swarm({ task: "Check sites", instructions: "Report uptime.", items: ["a.com", "b.com"] });
    expect(app.newThread).toHaveBeenCalledTimes(2);
    expect(send).toHaveBeenCalledWith({ kind: "bot", id: "b1", thread: "new-1" }, swarmPrompt("Check sites", "Report uptime.", "a.com", 0, 2));
    expect(merged).toContain("## 1. a.com\n\nanswer of new-1");
    expect(merged).toContain("## 2. b.com\n\n(Ended: error)");
    expect(textOf(merged).split("## 2.")[1]!.length).toBeLessThan(SWARM_PART_CHARS + 20);
    // The chat's card hears each part: started, then done or failed, with its thread.
    expect(emit).toHaveBeenLastCalledWith("swarm", { conversationId: "t1", task: "Check sites", botId: "b1", parallel: 3, parts: [
      { item: "a.com", conversationId: "new-1", status: "done" }, { item: "b.com", conversationId: "new-2", status: "failed" }] });
  });

  it("refuses a swarm of the wrong size and gives swarm threads no swarm of their own", async () => {
    const { run, ctx, plan, swarm } = setup();
    await expect(run("swarm", { task: "t", instructions: "i", items: ["one"] })).rejects.toThrow(/2 to 8/);
    await expect(run("swarm", { task: "t", instructions: "i", items: Array.from({ length: 9 }, (_, index) => `${index}`) })).rejects.toThrow(/2 to 8/);
    await swarm({ task: "t", instructions: "i", items: ["x", "y"] });
    const nested = threads.tools!({ ...plan, chat: { kind: "bot", id: "b1", thread: "new-1" }, conversationId: "new-1" }, ctx);
    expect(nested.map((entry) => entry.name)).not.toContain("swarm");
  });

  it("stops waiting when the call is aborted", async () => {
    const { app, swarm } = setup();
    const stop = new AbortController();
    vi.mocked(app.waitForRun).mockImplementation((_id, signal) => new Promise((_resolve, reject) => signal?.addEventListener("abort", () => reject(new Error("aborted")))));
    const pending = swarm({ task: "t", instructions: "i", items: ["x", "y"] }, { run: true }, stop.signal);
    await vi.waitFor(() => expect(app.newThread).toHaveBeenCalled());
    stop.abort();
    await expect(pending).rejects.toThrow(/stopped/);
  });

  it("waits for Run on its card: the person's edited parts and at-once count run (kept for next time), and Cancel runs nothing", async () => {
    const { app, send, swarm, files, run, emit, ctx } = setup();
    await swarm({ task: "Check", instructions: "Report.", items: ["a", "b", "c"] }, { run: true, items: ["a", "c"], parallel: 1 });
    expect(app.newThread).toHaveBeenCalledTimes(2);
    expect(send).toHaveBeenLastCalledWith({ kind: "bot", id: "b1", thread: "new-2" }, swarmPrompt("Check", "Report.", "c", 1, 2));
    expect(files.get("swarm.json")).toEqual({ b1: 1 });
    await expect(swarm({ task: "Check", instructions: "Report.", items: ["a", "b"] }, { run: false })).rejects.toThrow(/cancelled/);
    expect(app.newThread).toHaveBeenCalledTimes(2);
    // A plan shows its saved at-once count, and waits in plans() until answered.
    const waiting = run("swarm", { task: "Again", instructions: "Report.", items: ["a", "b"] });
    await vi.waitFor(async () => expect(await threads.handlers!.plans!(ctx, "t1")).toEqual([expect.objectContaining({ task: "Again", parallel: 1 })]));
    const { id } = (await threads.handlers!.plans!(ctx, "t1") as { id: string }[])[0]!;
    await threads.handlers!.decide!(ctx, id, { run: false });
    await expect(waiting).rejects.toThrow(/cancelled/);
    void emit;
  });

  it("lists models by words, marks the current one, and counts the rest", async () => {
    const models: DesktopModel[] = [
      { id: "alias-large", resolvesTo: { id: "big-2", name: "Big 2" } },
      { id: "small-1", name: "Small One" },
      ...Array.from({ length: 40 }, (_, index) => ({ id: `extra-${index}` })),
    ];
    const { run } = setup({ models });
    expect(await run("list_models", { search: "big" })).toBe("alias-large, now Big 2 (current)");
    expect(await run("list_models", { search: "small one" })).toBe("small-1: Small One");
    const all = textOf(await run("list_models")).split("\n");
    expect(all).toHaveLength(31);
    expect(all.at(-1)).toBe("12 more match; narrow the search.");
    expect(await run("list_models", { search: "nothing" })).toBe("No model matches.");
  });

  it("messages the person through the inbox with the first line as headline", async () => {
    const { app, run, tool } = setup();
    expect(tool("message_person").approval).toBe("never");
    // Its card's Run, Edit and Cancel are the approval.
    expect(tool("swarm").approval).toBe("never");
    await run("message_person", { message: "\nDeploy finished\nAll green." });
    expect(app.postInbox).toHaveBeenCalledWith({ kind: "messaged", chat: { kind: "bot", id: "b1", thread: "t1" }, conversationId: "t1", botId: "b1", headline: "Deploy finished", text: "Deploy finished\nAll green." });
    await expect(run("message_person", { message: "  " })).rejects.toThrow(/empty/);
  });
});
