import { describe, expect, it, vi } from "vitest";
import type { Conversation, CrewBot, CrewChat, CrewRoster } from "../../shared.js";
import { testServices, type CrewAppServices } from "./services.js";
import { botThreadTools } from "./thread-tools.js";
import type { CrewFeatureContext, CrewRunPlan } from "./types.js";

const nova = (extra: Partial<CrewBot> = {}): CrewBot => ({
  id: "b1", name: "Nova", role: "", personality: "", model: "alias-large", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false,
  unread: false, paused: false, archivedAt: null, conversationId: "main", threads: ["t1"], createdAt: 0, extensions: {}, folders: [{ id: "f1", name: "Research", icon: "folder" }], threadMeta: {},
  settings: {} as CrewBot["settings"], ...extra,
});

function setup(conversationId = "main") {
  const roster: CrewRoster = { bots: [nova()], channels: [] } as unknown as CrewRoster;
  const app: CrewAppServices = testServices({
    newThread: vi.fn(async (botId: string) => ({ kind: "bot" as const, id: botId, thread: "new-1" })),
    renameConversation: vi.fn(async () => {}),
    waitForRun: vi.fn(async () => ({ status: "complete", text: "The thread's answer." })),
    models: vi.fn(async () => [{ id: "alias-small" }] as never),
    threadFolders: { save: vi.fn(async (_bot: string, folder: { name: string; icon: string }) => ({ id: "f2", ...folder })), setMeta: vi.fn(async () => {}) },
  });
  const send = vi.fn(async () => ({} as Conversation));
  const ctx = { id: "threads", roster: () => roster, send, app } as unknown as CrewFeatureContext;
  const plan: CrewRunPlan = { chat: { kind: "bot", id: "b1" } as CrewChat, conversationId, prompt: "", speaker: roster.bots[0]!, teammates: [] };
  const reporting = new Set<string>();
  const tools = botThreadTools(plan, ctx, reporting);
  const run = (name: string, args: Record<string, unknown>) => Promise.resolve(tools.find((tool) => tool.name === name)!.run(args, { plan, signal: new AbortController().signal }));
  return { app, send, run, reporting, tools };
}

describe("a bot's thread tools", () => {
  it("starts a titled thread on another model and, with report_back, returns its answer", async () => {
    const { app, send, run, reporting } = setup();
    expect(await run("start_thread", { title: "Second opinion", message: "Look again.", model: "alias-small", report_back: true })).toContain("The thread's answer.");
    expect(app.renameConversation).toHaveBeenCalledWith("new-1", "Second opinion");
    expect(send).toHaveBeenCalledWith({ kind: "bot", id: "b1", thread: "new-1" }, "Look again.", undefined, { model: "alias-small" });
    expect(reporting.has("new-1")).toBe(true);
    expect(await run("start_thread", { title: "On its own", message: "Go." })).toMatch(/runs on its own/);
    await expect(run("start_thread", { title: "x", message: "y", model: "nope" })).rejects.toThrow(/not a model you can use/);
  });
  it("leaves start_thread out of a thread that reports back", () => {
    const first = setup("t1");
    first.reporting.add("t1");
    expect(botThreadTools({ chat: { kind: "bot", id: "b1" }, conversationId: "t1", prompt: "", speaker: nova(), teammates: [] }, {} as CrewFeatureContext, first.reporting).map((tool) => tool.name)).toEqual(["close_thread", "chat_folders"]);
  });
  it("files a thread in a folder by name or id, closes it, and keeps the main thread out", async () => {
    const { app, run } = setup();
    expect(await run("chat_folders", { action: "list" })).toContain("Research (id f1)");
    expect(await run("chat_folders", { action: "create", name: "research" })).toMatch(/already have the folder Research/);
    expect(await run("chat_folders", { action: "create", name: "Drafts" })).toBe("Created the folder Drafts (id f2).");
    await run("chat_folders", { action: "move", folder_id: "Research", thread_id: "t1" });
    expect(app.threadFolders.setMeta).toHaveBeenLastCalledWith({ kind: "bot", id: "b1", thread: "t1" }, { folder: "f1" });
    await run("chat_folders", { action: "move", folder_id: "none", thread_id: "t1" });
    expect(app.threadFolders.setMeta).toHaveBeenLastCalledWith({ kind: "bot", id: "b1", thread: "t1" }, { folder: null });
    await expect(run("chat_folders", { action: "move", folder_id: "f1" })).rejects.toThrow(/main thread/);
    await run("close_thread", { thread_id: "t1" });
    expect(app.threadFolders.setMeta).toHaveBeenLastCalledWith({ kind: "bot", id: "b1", thread: "t1" }, { done: true });
  });
});
