import { mkdtemp, readFile, rm, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewBot, CrewChannel, CrewRoster, RunEvent, Turn } from "../../shared.js";
import type { CrewFeatureContext, CrewRunPlan } from "./types.js";
import { RETRY_LIMIT, RETRY_MESSAGE, board, problemTitle, type BoardApi } from "./board.js";
import type { BoardCard } from "./board-model.js";

let dir: string;
let ctx: CrewFeatureContext;
let turns: Turn[];
const emitted: { name: string; payload: unknown }[] = [];
const send = vi.fn(async () => ({}) as never);
const botOf = (id: string, name: string): CrewBot => ({ id, name, role: "", personality: "", model: "m", color: "green", pinned: false, hidden: false, unread: false, conversationId: `conv-${id}`, extensions: {} } as CrewBot);
const nova = botOf("nova", "Nova"), orin = botOf("orin", "Orin");
const team = { id: "team", name: "Launch team", leadId: "nova", memberIds: ["orin"], conversationId: "conv-team", extensions: {} } as unknown as CrewChannel;
const roster: CrewRoster = { bots: [nova, orin], channels: [team] };

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "crew-board-"));
  turns = []; emitted.length = 0; send.mockClear();
  ctx = {
    id: "board", dataDir: dir,
    readJson: async (file, fallback) => { try { return JSON.parse(await readFile(join(dir, file), "utf8")); } catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return fallback; throw error; } },
    writeJson: async (file, value) => { await mkdir(dir, { recursive: true }); await writeFile(join(dir, file), JSON.stringify(value)); },
    roster: () => roster, chatFor: () => null, setExtension: async () => {},
    emit: (name, payload) => emitted.push({ name, payload }), send,
    app: { history: async () => turns } as unknown as CrewFeatureContext["app"],
  };
});
afterEach(async () => { await rm(dir, { recursive: true, force: true }); });

const api = new Proxy({}, { get: (_t, name: string) => (...args: unknown[]) => (board.handlers![name] as (...a: unknown[]) => unknown)(ctx, ...args) }) as BoardApi;
const plan = (speaker: CrewBot, channel?: CrewChannel): CrewRunPlan => ({ chat: channel ? { kind: "channel", id: channel.id } : { kind: "bot", id: speaker.id }, conversationId: channel?.conversationId ?? speaker.conversationId, prompt: "", speaker, ...(channel ? { channel } : {}), teammates: [] });
const call = (speaker: CrewBot, name: string, args: Record<string, unknown>, channel?: CrewChannel) =>
  board.tools!(plan(speaker, channel), ctx).find((tool) => tool.name === name)!.run(args, { plan: plan(speaker, channel), signal: new AbortController().signal });
const runEnd = (conversationId: string, status: "complete" | "error" | "aborted" | "limit", runId = "run-1") =>
  board.onRunEnd!({ chat: conversationId === "conv-team" ? { kind: "channel", id: "team" } : { kind: "bot", id: conversationId.slice(5) }, conversationId, runId, status }, ctx);
const turn = (events: Partial<RunEvent>[], runId = "run-1"): Turn => ({ id: runId, index: 0, events: events.map((event, seq) => ({ seq, ts: 1, ...event }) as RunEvent) });

it("adds a card owned by the calling bot, or by the bot it names, inside its channel", async () => {
  expect(await call(nova, "board_add_card", { title: "Draft the plan", detail: "One page." }, team)).toMatch(/^Added card \[[0-9a-f]{8}\] Draft the plan · To do · Nova · #Launch team$/);
  await call(nova, "board_add_card", { title: "Research", owner: "orin", status: "doing" });
  const cards = await api.list();
  expect(cards.map((card) => [card.title, card.ownerId, card.channelId, card.status, card.createdBy])).toEqual([
    ["Draft the plan", "nova", "team", "todo", { kind: "bot", id: "nova" }], ["Research", "orin", null, "doing", { kind: "bot", id: "nova" }]]);
  await expect(call(nova, "board_add_card", { title: "x", owner: "Zed" })).rejects.toThrow(/board_bad_input: No bot is named "Zed"/);
  await expect(call(nova, "board_add_card", { title: "x".repeat(121) })).rejects.toThrow(/longer than 120/);
  expect(emitted.at(-1)?.name).toBe("changed");
});

it("keeps the tool list identical whatever the board holds", async () => {
  const before = JSON.stringify(board.tools!(plan(nova), ctx).map(({ name, description, parameters, readOnly, approval }) => ({ name, description, parameters, readOnly, approval })));
  await call(nova, "board_add_card", { title: "Anything" });
  const after = JSON.stringify(board.tools!(plan(nova), ctx).map(({ name, description, parameters, readOnly, approval }) => ({ name, description, parameters, readOnly, approval })));
  expect(after).toBe(before);
  expect(board.tools!(plan(nova), ctx).map((tool) => tool.name)).toEqual(["board_add_card", "board_list", "board_move_card", "board_update_card", "board_comment"]);
  expect(board.tools!(plan(nova), ctx).every((tool) => tool.approval === "never")).toBe(true);
});

it("lists by column, moves by short id under the state machine, updates and comments", async () => {
  await call(nova, "board_add_card", { title: "One" });
  const [card] = await api.list();
  const id = card!.id.slice(0, 8);
  expect(await call(orin, "board_move_card", { id, status: "done", note: "Shipped." })).toContain("· Done ·");
  await expect(call(orin, "board_move_card", { id, status: "doing" })).rejects.toThrow(/board_bad_move: A card in Done cannot move to Doing/);
  await call(orin, "board_update_card", { id, result: "It works.", owner: "Orin" });
  await call(orin, "board_comment", { id, text: "Thanks" });
  const [after] = await api.list();
  expect(after).toMatchObject({ result: "It works.", ownerId: "orin", status: "done" });
  expect(after!.comments.map((comment) => comment.text)).toEqual(["Shipped.", "Thanks"]);
  expect(after!.history.map((move) => [move.from, move.to])).toEqual([[null, "todo"], ["todo", "done"]]);
  expect(await call(nova, "board_list", {})).toBe(`Done (1)\n- [${id}] One · Done · Orin`);
  expect(await call(nova, "board_list", { owner: "me" })).toBe("The board has no matching cards.");
});

it("reorders within a column and refuses unknown cards", async () => {
  for (const title of ["A", "B", "C"]) await api.create({ title });
  const [a, , c] = await api.list();
  await api.move(c!.id, "todo", 0);
  await api.move(a!.id, "review");
  const titles = (cards: BoardCard[], status: string) => cards.filter((card) => card.status === status).sort((x, y) => x.order - y.order).map((card) => card.title);
  const cards = await api.list();
  expect(titles(cards, "todo")).toEqual(["C", "B"]);
  expect(titles(cards, "review")).toEqual(["A"]);
  await expect(api.move("missing", "todo")).rejects.toThrow(/board_not_found/);
  expect(await api.remove(a!.id)).toBe(true);
  expect((await api.list()).length).toBe(2);
});

it("reads an unparsable board as empty and skips a bad card", async () => {
  await writeFile(join(dir, "board.json"), "{not json");
  expect(await api.list()).toEqual([]);
  await rm(join(dir, "board.json"));
  const fresh = { ...ctx };
  await writeFile(join(dir, "board.json"), JSON.stringify({ version: 1, cards: [{ id: "x" }, { id: "ok", title: "Kept", status: "review" }] }));
  const cards = await (board.handlers!.list as (c: CrewFeatureContext) => Promise<BoardCard[]>)(fresh);
  expect(cards.map((card) => card.title)).toEqual(["Kept"]);
});

it("asks the owner to work on a card and moves it by how the run ends", async () => {
  const card = await api.create({ title: "Write tests", detail: "Cover the board.", ownerId: "orin" });
  await api.work(card.id);
  expect(send).toHaveBeenCalledWith({ kind: "bot", id: "orin" }, expect.stringContaining("Write tests"));
  expect((await api.list())[0]).toMatchObject({ status: "doing", run: { conversationId: "conv-orin", kind: "work" } });
  await expect(api.work(card.id)).rejects.toThrow(/already working/);
  turns = [turn([{ type: "text", delta: "All done." }])];
  await runEnd("conv-orin", "complete");
  expect((await api.list())[0]).toMatchObject({ status: "review", run: null });

  await api.work(card.id);
  turns = [turn([{ type: "text", delta: "Which framework should I use?" }])];
  await runEnd("conv-orin", "complete");
  expect((await api.list())[0]!.status).toBe("waiting");

  await api.work(card.id);
  turns = [turn([{ type: "error", message: "Gateway unavailable" }])];
  await runEnd("conv-orin", "error");
  const failed = (await api.list())[0]!;
  expect(failed.status).toBe("waiting");
  expect(failed.comments.at(-1)?.text).toBe("The run stopped: Gateway unavailable");
  // Board work reports on its own card, never as a second problem card.
  expect((await api.list()).length).toBe(1);
});

it("turns a failed run into one problem card per chat, retries it at most twice, and ignores a stop", async () => {
  turns = ["run-1", "run-2"].map((id) => turn([{ type: "error", message: "Model refused the request" }], id));
  await runEnd("conv-nova", "error");
  await runEnd("conv-nova", "error", "run-2");
  await runEnd("conv-orin", "aborted");
  const [problem, ...rest] = await api.list();
  expect(rest).toEqual([]);
  expect(problem).toMatchObject({ title: "Nova: Model refused the request", status: "waiting", ownerId: "nova", problem: { count: 2, retries: 0 } });
  expect(problem!.detail).toBe("Nova hit a problem in its own chat: Model refused the request");

  for (let attempt = 1; attempt <= RETRY_LIMIT; attempt += 1) {
    await api.retry(problem!.id);
    expect(send).toHaveBeenLastCalledWith({ kind: "bot", id: "nova" }, RETRY_MESSAGE);
    await runEnd("conv-nova", "error");
  }
  await expect(api.retry(problem!.id)).rejects.toThrow(/retried 2 times/);
  turns = [];
  await runEnd("conv-team", "limit");
  const team = (await api.list()).find((card) => card.channelId === "team")!;
  expect(team.detail).toBe('Nova hit a problem in the channel "Launch team": It reached its step limit before finishing.');
});

it("closes a successful retry as done and sends running work back to To do after a restart", async () => {
  turns = [turn([{ type: "error", message: "Boom" }])];
  await runEnd("conv-nova", "error");
  const [problem] = await api.list();
  await api.retry(problem!.id);
  turns = [turn([{ type: "text", delta: "Fixed." }])];
  await runEnd("conv-nova", "complete");
  expect((await api.list())[0]!.status).toBe("done");
  const card = await api.create({ title: "Long job", ownerId: "nova" });
  await api.work(card.id);
  const restarted = { ...ctx };
  await board.onReady!(restarted);
  const after = (await (board.handlers!.list as (c: CrewFeatureContext) => Promise<BoardCard[]>)(restarted)).find((entry) => entry.id === card.id)!;
  expect(after).toMatchObject({ status: "todo", run: null });
});

it("reports a run that could not start on its card", async () => {
  send.mockRejectedValueOnce(new Error("Sign in first."));
  const card = await api.create({ title: "Blocked", ownerId: "nova" });
  await api.work(card.id);
  await vi.waitFor(async () => expect((await api.list())[0]).toMatchObject({ status: "waiting", run: null }));
  expect((await api.list())[0]!.comments.at(-1)?.text).toBe("Could not start: Sign in first.");
  expect(emitted).toContainEqual({ name: "problem", payload: { message: "Board: Sign in first." } });
});

it("forgets a removed bot as owner", async () => {
  await api.create({ title: "Mine", ownerId: "orin", channelId: "team" });
  await board.onRemoved!("bot", orin, ctx);
  await board.onRemoved!("channel", team, ctx);
  expect((await api.list())[0]).toMatchObject({ ownerId: null, channelId: null });
});

it("titles a problem without the status code and cuts long ones at a word", () => {
  expect(problemTitle("Wren", "400 (invalid_request_error): The model rejected this request.")).toBe("Wren: The model rejected this request.");
  expect(problemTitle("Wren", `${"word ".repeat(30)}`)).toMatch(/^Wren: (word ){13}word\.\.\.$/);
});
