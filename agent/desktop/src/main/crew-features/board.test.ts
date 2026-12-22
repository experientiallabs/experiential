import { mkdtemp, readFile, rm, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewBot, CrewChannel, CrewRoster, RunEvent, Turn } from "../../shared.js";
import type { CrewFeatureContext, CrewRunPlan } from "./types.js";
import { board, deskOf, type BoardApi } from "./board.js";
import { DISPATCH, unattendedLimit } from "./board-dispatch.js";
import { BALANCE_TTL_MS, pauseFor } from "./board-caps.js";
import { PROBLEM_LIMITS, RETRY_LEAD, problemLine } from "./board-problems.js";
import { changeLines } from "./board-catchup.js";
import type { BoardCard } from "./board-model.js";
import { unusedContext } from "./context.fixture.js";

let dir: string;
let ctx: CrewFeatureContext;
let turns: Turn[];
let clock: number;
let working: Set<string>;
let balance: number | null;
let slots: { active: { conversationId: string; runId: string }[]; queued: { conversationId: string | null }[]; limit: number };
const emitted: { name: string; payload: unknown }[] = [];
const send = vi.fn(async (..._args: unknown[]) => ({}) as never);
const stop = vi.fn(async (_id: string) => {});
const botOf = (id: string, name: string): CrewBot => ({ id, name, role: "", personality: "", model: "m", color: "green", pinned: false, hidden: false, unread: false, conversationId: `conv-${id}`, extensions: {} } as CrewBot);
const nova = botOf("nova", "Nova"), orin = botOf("orin", "Orin"), wren = botOf("wren", "Wren");
const team = { id: "team", name: "Launch team", leadId: "nova", memberIds: ["orin"], conversationId: "conv-team", extensions: {} } as unknown as CrewChannel;
const roster: CrewRoster = { bots: [nova, orin, wren], channels: [team] };

function context(): CrewFeatureContext {
  return {
    ...unusedContext(),
    id: "board", dataDir: dir,
    readJson: async (file, fallback) => { try { return JSON.parse(await readFile(join(dir, file), "utf8")); } catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return fallback; throw error; } },
    writeJson: async (file, value) => { await mkdir(dir, { recursive: true }); await writeFile(join(dir, file), JSON.stringify(value)); },
    roster: () => roster, chatFor: (id) => id === "conv-team" ? { kind: "channel", id: "team" } : { kind: "bot", id: id.slice(5) }, setExtension: async () => {},
    emit: (name, payload) => emitted.push({ name, payload }), send: send as CrewFeatureContext["send"],
    app: { history: async () => turns, isWorking: (id: string) => working.has(id), runSlots: () => slots, stop, gateway: async () => null,
      accountUsage: async () => ({ balanceCredits: balance, daily: null }) } as unknown as CrewFeatureContext["app"],
  };
}

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "crew-board-"));
  turns = []; emitted.length = 0; send.mockClear(); stop.mockClear(); working = new Set(); balance = null;
  slots = { active: [], queued: [], limit: 6 };
  clock = Date.now();
  ctx = context();
  // Launched well before now, so the restart grace is over unless a test says otherwise.
  deskOf(ctx, () => clock);
  clock += DISPATCH.graceMs + 1;
});
afterEach(async () => { deskOf(ctx).dispatcher.stop(); await rm(dir, { recursive: true, force: true }); });

const api = new Proxy({}, { get: (_t, name: string) => (...args: unknown[]) => (board.handlers![name] as (...a: unknown[]) => unknown)(ctx, ...args) }) as BoardApi;
const plan = (speaker: CrewBot, channel?: CrewChannel): CrewRunPlan => ({ chat: channel ? { kind: "channel", id: channel.id } : { kind: "bot", id: speaker.id }, conversationId: channel?.conversationId ?? speaker.conversationId, prompt: "", speaker, ...(channel ? { channel } : {}), teammates: [] });
const call = (speaker: CrewBot, name: string, args: Record<string, unknown>, channel?: CrewChannel) =>
  board.tools!(plan(speaker, channel), ctx).find((tool) => tool.name === name)!.run(args, { plan: plan(speaker, channel), signal: new AbortController().signal });
const chatOf = (conversationId: string) => ctx.chatFor(conversationId)!;
const runStart = (conversationId: string, runId = "run-1") => board.onRunStart!({ chat: chatOf(conversationId), conversationId, runId }, ctx);
const runEnd = (conversationId: string, status: "complete" | "error" | "aborted" | "limit", runId = "run-1") =>
  board.onRunEnd!({ chat: chatOf(conversationId), conversationId, runId, status }, ctx);
const turn = (events: Partial<RunEvent>[], runId = "run-1"): Turn => ({ id: runId, index: 0, events: events.map((event, seq) => ({ seq, ts: clock, ...event }) as RunEvent) });
const kick = () => deskOf(ctx).dispatcher.kick();
const only = async () => (await api.list())[0]!;

it("adds a card owned by the calling bot, or by the bot it names, inside its channel", async () => {
  expect(await call(nova, "board_add_card", { title: "Draft the plan", detail: "One page.", due: "2026-12-31" }, team)).toMatch(/^Added card \[[0-9a-f]{8}\] Draft the plan · To do · Nova · #Launch team$/);
  await call(nova, "board_add_card", { title: "Research", owner: "orin", review: false });
  const cards = await api.list();
  expect(cards.map((card) => [card.title, card.ownerId, card.channelId, card.autoStart, card.review])).toEqual([
    ["Draft the plan", "nova", "team", false, true], ["Research", "orin", null, true, false]]);
  expect(cards[0]!.dueAt).toBe(Date.parse("2026-12-31"));
  await expect(call(nova, "board_add_card", { title: "x", owner: "Zed" })).rejects.toThrow(/board_bad_input: No bot is named "Zed"/);
  await expect(call(nova, "board_add_card", { title: "x".repeat(121) })).rejects.toThrow(/longer than 120/);
});

it("keeps the tool list identical whatever the board holds", async () => {
  const shape = () => JSON.stringify(board.tools!(plan(nova), ctx).map(({ name, description, parameters, readOnly, approval }) => ({ name, description, parameters, readOnly, approval })));
  const before = shape();
  await call(nova, "board_add_card", { title: "Anything" });
  expect(shape()).toBe(before);
  expect(board.tools!(plan(nova), ctx).map((tool) => tool.name)).toEqual(["board_add_card", "board_list", "board_move_card", "board_update_card", "board_comment", "problem_retry"]);
  expect(board.tools!(plan(nova), ctx).every((tool) => tool.approval === "never")).toBe(true);
});

it("lists by column, moves by short id under the state machine, keeps earlier results as versions", async () => {
  await call(nova, "board_add_card", { title: "One" });
  const id = (await only()).id.slice(0, 8);
  await call(orin, "board_update_card", { id, result: "First draft." });
  expect(await call(orin, "board_move_card", { id, status: "done", note: "Shipped." })).toContain("· Done ·");
  await expect(call(orin, "board_move_card", { id, status: "doing" })).rejects.toThrow(/board_bad_move: A card in Done cannot move to Doing/);
  await call(orin, "board_update_card", { id, result: "It works.", owner: "Orin" });
  const after = await only();
  expect(after).toMatchObject({ result: "It works.", ownerId: "orin", status: "done", resultBy: { kind: "bot", id: "orin" } });
  expect(after.versions.map((version) => version.text)).toEqual(["First draft."]);
  expect(after.history.map((move) => [move.from, move.to])).toEqual([[null, "todo"], ["todo", "done"]]);
  expect(await call(nova, "board_list", {})).toBe(`Done (1)\n- [${id}] One · Done · Orin`);
});

it("reorders within a column, reads a broken file as empty and skips a bad card", async () => {
  for (const title of ["A", "B", "C"]) await api.create({ title });
  const [a, , c] = await api.list();
  await api.move(c!.id, "todo", 0);
  await api.move(a!.id, "review");
  const titles = (cards: BoardCard[], status: string) => cards.filter((card) => card.status === status).sort((x, y) => x.order - y.order).map((card) => card.title);
  expect(titles(await api.list(), "todo")).toEqual(["C", "B"]);
  await expect(api.move("missing", "todo")).rejects.toThrow(/board_not_found/);
  await writeFile(join(dir, "board.json"), JSON.stringify({ version: 1, cards: [{ id: "x" }, { id: "ok", title: "Kept", status: "review" }] }));
  const fresh = context();
  expect((await (board.handlers!.list as (c: CrewFeatureContext) => Promise<BoardCard[]>)(fresh)).map((card) => card.title)).toEqual(["Kept"]);
  await writeFile(join(dir, "board.json"), "{not json");
  expect(await (board.handlers!.list as (c: CrewFeatureContext) => Promise<BoardCard[]>)(context())).toEqual([]);
});

it("starts an assigned card's work without a click and moves it by how the run ends", async () => {
  await api.create({ title: "Write tests", detail: "Cover the board.", ownerId: "orin" });
  await kick();
  expect(send).toHaveBeenCalledWith({ kind: "bot", id: "orin" }, expect.stringContaining("Write tests"));
  expect(await only()).toMatchObject({ status: "doing", run: { conversationId: "conv-orin", auto: true } });
  await runStart("conv-orin");
  expect((await only()).run?.runId).toBe("run-1");
  turns = [turn([{ type: "text", delta: "All done." }])];
  await runEnd("conv-orin", "complete");
  expect(await only()).toMatchObject({ status: "review", run: null });

  // Without approval it goes straight to Done; a question waits on the person, whose reply resumes it.
  const card = await only();
  await api.update(card.id, { review: false });
  await api.move(card.id, "todo");
  await kick();
  turns = [turn([{ type: "text", delta: "Which framework should I use?" }], "run-2")];
  await runStart("conv-orin", "run-2");
  await runEnd("conv-orin", "complete", "run-2");
  expect(await only()).toMatchObject({ status: "waiting", awaiting: "conv-orin" });
  await runStart("conv-orin", "run-3");
  expect(await only()).toMatchObject({ status: "doing", run: { runId: "run-3", auto: false } });
  turns = [turn([{ type: "text", delta: "Used vitest." }], "run-3")];
  await runEnd("conv-orin", "complete", "run-3");
  expect((await only()).status).toBe("done");
});

it("does not start a bot's own tracking card, a second card for a busy bot, or anything when switched off", async () => {
  await call(orin, "board_add_card", { title: "My own note" });
  await api.create({ title: "First", ownerId: "nova" });
  await api.create({ title: "Second", ownerId: "nova" });
  await kick();
  expect(send).toHaveBeenCalledTimes(1);
  expect((await api.list()).map((card) => card.status)).toEqual(["todo", "doing", "todo"]);
  await api.setSettings({ autoDispatch: false });
  await api.create({ title: "Third", ownerId: "wren" });
  await kick();
  expect(send).toHaveBeenCalledTimes(1);
});

it("leaves a run slot for the person and waits out the restart grace", async () => {
  slots = { active: [], queued: [], limit: 2 };
  await api.create({ title: "A", ownerId: "nova" });
  await api.create({ title: "B", ownerId: "orin" });
  await kick();
  // Let the passes the two creates queued finish while the cap still holds.
  await new Promise((resolve) => setTimeout(resolve, 20));
  await kick();
  expect(send).toHaveBeenCalledTimes(1);

  clock += 1;
  const restarted = context();
  deskOf(restarted, () => clock);
  const restartedApi = board.handlers!.list as (c: CrewFeatureContext) => Promise<BoardCard[]>;
  send.mockClear();
  slots = { active: [], queued: [], limit: 6 };
  await deskOf(restarted).dispatcher.kick();
  expect(send).not.toHaveBeenCalled();
  clock += DISPATCH.graceMs;
  await deskOf(restarted).dispatcher.kick();
  expect(send).toHaveBeenCalledWith({ kind: "bot", id: "orin" }, expect.stringContaining("B"));
  expect((await restartedApi(restarted)).length).toBe(2);
  deskOf(restarted).dispatcher.stop();
});

it("retries a failed unattended run with backoff and stops after three tries", async () => {
  await api.create({ title: "Flaky", ownerId: "orin" });
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    await kick();
    await runStart("conv-orin", `run-${attempt}`);
    turns = [turn([{ type: "error", message: "Gateway unavailable" }], `run-${attempt}`)];
    await runEnd("conv-orin", "error", `run-${attempt}`);
    const card = await only();
    if (attempt < 3) {
      expect(card).toMatchObject({ status: "todo", attempts: attempt, retryAt: clock + DISPATCH.backoffMs * 2 ** (attempt - 1) });
      await kick();
      expect(send).toHaveBeenCalledTimes(attempt);
      clock = card.retryAt!;
    } else expect(card).toMatchObject({ status: "waiting", attempts: 3 });
  }
  expect((await only()).comments.at(-1)?.text).toBe("Stopped after 3 tries.");
  // Board work never raises a separate problem.
  expect(await api.problems()).toEqual([]);
});

it("treats a start that never began as refused, and stops an unattended run past its limits", async () => {
  send.mockRejectedValueOnce(new Error("Sign in first."));
  await api.create({ title: "Blocked", ownerId: "nova" });
  await kick();
  await vi.waitFor(async () => expect(await only()).toMatchObject({ status: "todo", attempts: 1, run: null }));
  expect((await only()).comments.at(-1)?.text).toBe("Could not start: Sign in first.");
  // The owner's chat gets a "could not start" problem row.
  await vi.waitFor(async () => expect(await api.problems()).toEqual([expect.objectContaining({ kind: "start", botId: "nova", error: "Sign in first.", chat: { kind: "bot", id: "nova" } })]));
  clock += DISPATCH.backoffMs;
  await kick();
  await runStart("conv-nova", "run-9");
  turns = [turn([{ type: "turn" }], "run-9")];
  clock += 16 * 60_000;
  await kick();
  expect(stop).toHaveBeenCalledWith("conv-nova");
  await runEnd("conv-nova", "aborted", "run-9");
  expect(await only()).toMatchObject({ status: "waiting" });
  expect((await only()).comments.at(-1)?.text).toBe("The run stopped: No progress for 15 minutes; stopped.");
});

it("knows the unattended limits", () => {
  const at = (type: string, extra: Record<string, unknown> = {}) => ({ seq: 0, ts: 0, type, ...extra }) as RunEvent;
  expect(unattendedLimit([at("turn")], 0, 60_000)).toBeNull();
  expect(unattendedLimit(Array.from({ length: 5 }, () => at("tool_end", { isError: true, output: "The user declined this tool request." })), 0, 1)).toMatch(/5 tool requests were declined/);
  expect(unattendedLimit(Array.from({ length: 400 }, () => at("turn")), 0, 1)).toMatch(/400 model requests/);
  expect(unattendedLimit([{ ...at("turn"), ts: 4 * 3_600_000 - 1 }], 0, 4 * 3_600_000)).toMatch(/4 hours/);
});

it("brings a set-aside card back at its time and hands it to its owner", async () => {
  await call(orin, "board_add_card", { title: "Check the logs" });
  const id = (await only()).id.slice(0, 8);
  await call(orin, "board_move_card", { id, status: "later", until_minutes: 30, note: "Look again after the deploy." });
  expect(await only()).toMatchObject({ status: "later", laterNote: "Look again after the deploy.", laterCount: 1 });
  await kick();
  expect(send).not.toHaveBeenCalled();
  clock = Date.now() + 31 * 60_000;
  await kick();
  expect(send).toHaveBeenCalledWith({ kind: "bot", id: "orin" }, expect.stringContaining("Check the logs"));
  expect((await only()).comments.some((comment) => comment.text === "Back from Later: Look again after the deploy.")).toBe(true);
  await expect(call(orin, "board_move_card", { id, status: "doing", until_minutes: 5 })).rejects.toThrow(/until_minutes/);
});

it("raises one problem per chat, reports it to the chosen bot, queues and folds reports, and mutes repeats", async () => {
  await api.setSettings({ reportTo: "nova" });
  turns = [turn([{ type: "run_start", prompt: "Draft the plan" }, { type: "error", message: "400 (invalid_request_error): Model refused the request" }])];
  await runEnd("conv-wren", "error");
  let [problem] = await api.problems();
  expect(problem).toMatchObject({ chat: { kind: "bot", id: "wren" }, status: "reported", reportTo: "nova", count: 1, lastRequest: "Draft the plan" });
  expect(send).toHaveBeenLastCalledWith({ kind: "bot", id: "nova" }, expect.stringContaining("Wren hit a problem in its own chat: Model refused the request"));
  expect(String(send.mock.lastCall![1])).toContain("information only");
  // A report turn that fails never reports itself.
  await runEnd("conv-nova", "error");
  expect((await api.problems()).length).toBe(1);

  // While Nova works, the next report waits; it goes out when Nova is free.
  working.add("conv-nova");
  await runEnd("conv-wren", "error", "run-2");
  expect((await api.problems())[0]).toMatchObject({ status: "queued", count: 2 });
  working.clear();
  await kick();
  expect((await api.problems())[0]!.status).toBe("reported");
  for (let index = 3; index <= 7; index += 1) { await runEnd("conv-wren", "error", `run-${index}`); await runEnd("conv-nova", "complete", "report"); }
  [problem] = await api.problems();
  expect(problem!.count).toBe(7);
  expect(problem!.muted).toBe(true);
  expect(send.mock.calls.filter(([chat]) => (chat as { id: string }).id === "nova").length).toBeLessThanOrEqual(PROBLEM_LIMITS.turnsPerHour);
});

it("retries a problem with its guards, and closes it when the retry works", async () => {
  turns = [turn([{ type: "error", message: "Boom" }])];
  await runEnd("conv-wren", "error");
  const [problem] = await api.problems();
  // Only the bot the problem was reported to may retry it with the tool.
  await expect(call(orin, "problem_retry", { id: problem!.id.slice(0, 8) })).rejects.toThrow(/Only the bot this problem was reported to/);
  working.add("conv-wren");
  await expect(api.retryProblem(problem!.id)).rejects.toThrow(/working right now/);
  working.clear();
  await api.retryProblem(problem!.id);
  expect(send).toHaveBeenLastCalledWith({ kind: "bot", id: "wren" }, expect.stringContaining(RETRY_LEAD));
  turns = [turn([{ type: "error", message: "Boom again" }], "run-2")];
  await runEnd("conv-wren", "error", "run-2");
  expect((await api.problems())[0]).toMatchObject({ status: "open", count: 2, retries: 1, runId: "run-2" });
  turns = [turn([], "run-2"), turn([], "run-3")];
  await expect(api.retryProblem(problem!.id)).rejects.toThrow(/run again since/);
  turns = [turn([], "run-2")];
  await api.retryProblem(problem!.id);
  await runEnd("conv-wren", "complete", "run-4");
  expect((await api.problems())[0]!.status).toBe("resolved");
  turns = [turn([{ type: "error", message: "Boom" }], "run-5")];
  await runEnd("conv-wren", "error", "run-5");
  const next = (await api.problems()).find((entry) => entry.status === "open")!;
  await api.retryProblem(next.id); await runEnd("conv-wren", "error", "run-5");
  await api.retryProblem(next.id); await runEnd("conv-wren", "error", "run-5");
  await expect(api.retryProblem(next.id)).rejects.toThrow(/retried 2 times/);
  await runEnd("conv-orin", "aborted");
  expect((await api.problems()).every((entry) => entry.chat.id === "wren")).toBe(true);
});

it("titles problems without status codes and lists catch-up changes since the last look", async () => {
  expect(problemLine("400 (invalid_request_error): The model rejected this request.")).toBe("The model rejected this request.");
  await api.create({ title: "Old", ownerId: null });
  const since = Date.now() + 1;
  const card = await only();
  expect(changeLines(roster, [card], [], since)).toEqual([]);
  expect(changeLines(roster, [{ ...card, history: [...card.history, { by: { kind: "bot", id: "nova" }, from: "todo", to: "done", at: since + 5 }] }], [], since))
    .toEqual(['Nova moved "Old" from To do to Done.']);
  await expect(api.catchUp()).rejects.toThrow(/Sign in to catch up/);
});

it("pauses every automatic start while the account has no credits, and goes on once they return", async () => {
  balance = 0;
  await api.create({ title: "Unattended work", ownerId: "orin" });
  await kick();
  expect(send).not.toHaveBeenCalled();
  expect(await api.settings()).toMatchObject({ dispatchPause: { reason: "credits", until: null } });
  expect(emitted.some((entry) => entry.name === "settings" && (entry.payload as { dispatchPause: unknown }).dispatchPause !== null)).toBe(true);
  // A start the person makes by hand is not held by this check.
  balance = 25;
  await kick();
  expect(send).not.toHaveBeenCalled();
  clock += BALANCE_TTL_MS;
  await kick();
  expect(send).toHaveBeenCalledWith({ kind: "bot", id: "orin" }, expect.stringContaining("Unattended work"));
  expect((await api.settings()).dispatchPause).toBeNull();
});

it("reads the app's spend limit before the balance and keeps when a pause began", () => {
  const cap = { cap: { credits: 10, period: "month" as const }, spent: 10, reached: true, ratio: 1, resetsAt: 5_000 };
  expect(pauseFor({ appCap: cap, balanceCredits: 0 }, 100, null)).toEqual({ reason: "app-cap", since: 100, until: 5_000 });
  expect(pauseFor({ appCap: cap, balanceCredits: 3 }, 200, { reason: "app-cap", since: 100, until: 5_000 })).toEqual({ reason: "app-cap", since: 100, until: 5_000 });
  expect(pauseFor({ appCap: { ...cap, reached: false }, balanceCredits: null }, 200, null)).toBeNull();
  expect(pauseFor({ appCap: null, balanceCredits: 0 }, 300, { reason: "app-cap", since: 100, until: 5_000 })).toEqual({ reason: "credits", since: 300, until: null });
});

it("adds a batch of cards whole, makes a card wait for others, and starts it once they are done", async () => {
  const sixteen = Array.from({ length: 16 }, (_value, index) => ({ title: `Card ${index}` }));
  await expect(call(nova, "board_add_card", { items: sixteen })).rejects.toThrow(/1 to 15 cards. Nothing was added/);
  await expect(call(nova, "board_add_card", { items: [{ title: "A" }, { title: "B", needs: ["Nope"] }] })).rejects.toThrow(/Item 2: .*Nothing was added/);
  expect(await api.list()).toEqual([]);

  const added = await call(nova, "board_add_card", { items: [{ title: "Draft", owner: "Orin", labels: ["launch", "Launch", "copy"] }, { title: "Review", owner: "Orin", needs: ["Draft"] }] });
  expect(added).toMatch(/^Added 2 cards:\n- \[[0-9a-f]{8}\] Draft · To do · Orin · launch, copy\n- \[[0-9a-f]{8}\] Review · To do · Orin · waiting for \[[0-9a-f]{8}\] Draft$/);
  const [draft, review] = await api.list();
  expect(review!.needs).toEqual([draft!.id]);
  expect(draft!.labels).toEqual(["launch", "copy"]);
  // A loop is refused: Draft cannot wait for Review, which waits for it.
  await expect(api.update(draft!.id, { needs: [review!.id] })).rejects.toThrow(/already waits for "Draft"/);

  await kick();
  expect(send).toHaveBeenCalledTimes(1);
  expect(send).toHaveBeenLastCalledWith({ kind: "bot", id: "orin" }, expect.stringContaining("Draft"));
  await runStart("conv-orin");
  turns = [turn([{ type: "text", delta: "Drafted." }])];
  await runEnd("conv-orin", "complete");
  // Review still waits: Draft is in Review, not Done.
  expect(send).toHaveBeenCalledTimes(1);
  await api.move(draft!.id, "done");
  await kick();
  expect(send).toHaveBeenCalledTimes(2);
  expect(String(send.mock.lastCall![1])).toMatch(/Review[\s\S]*Done before it:\n- \[[0-9a-f]{8}\] Draft/);

  // A bot working on a card cannot add a batch; a deleted card stops holding the ones that waited for it.
  await expect(call(orin, "board_add_card", { items: [{ title: "More" }] })).rejects.toThrow(/working on a board card/);
  const third = await api.create({ title: "Later", needs: [review!.id] });
  await api.remove(review!.id);
  expect((await api.list()).find((card) => card.id === third.id)!.needs).toEqual([]);
});

it("reports a problem to the Chief of Staff by default, shows the report's first line, and leaves a failed hand-off to the bot that handed it", async () => {
  const chiefCtx = ctx.app as unknown as { chiefOfStaff?: () => string | null };
  chiefCtx.chiefOfStaff = () => "nova";
  turns = [turn([{ type: "run_start", prompt: "Draft the plan" }, { type: "error", message: "400: Model refused the request" }])];
  await runEnd("conv-wren", "error");
  expect((await api.problems())[0]).toMatchObject({ status: "reported", reportTo: "nova" });
  turns = [turn([{ type: "text", delta: "Wren's model refused it.\nSwitch Wren to another model." }], "report-1")];
  await runStart("conv-nova", "report-1");
  await runEnd("conv-nova", "complete", "report-1");
  expect((await api.problems())[0]).toMatchObject({ reportRunId: "report-1", reportLine: "Wren's model refused it." });

  // Orin's failed hand-off in the channel is not a Problems row.
  turns = [turn([{ type: "run_start", prompt: "Nova handed you this in \"Launch team\": research pricing" }, { type: "error", message: "400: bad request" }], "run-9")];
  await runEnd("conv-team", "error", "run-9");
  expect((await api.problems()).length).toBe(1);
  delete chiefCtx.chiefOfStaff;
});
