import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type FakeGateway, type FakeTurn, startFakeGateway } from "../testing/fake-gateway.js";
import { AgentSession } from "@earendil-works/pi-coding-agent";
import { readEventLog } from "./event-log.js";
import type { EventPushBody, RunEvent, RunSpec, RunStatus } from "./protocol.js";
import { INTERRUPTED_TOOL_TEXT, RESUME_NOTE } from "./recovery.js";
import { mediaOf, subagentSpend, runOnce, type RunnerOptions, STOPPED_NOTE, toolProgress } from "./runner.js";
import { freshState, saveState } from "./state.js";

let root: string;
let sessionDir: string;
let workDir: string;
let gateway: FakeGateway;
const runId = "11111111-2222-3333-4444-555555555555";

function runDir(): string {
  return join(sessionDir, "runs", runId);
}

function writeSpec(overrides: Partial<RunSpec> = {}): void {
  const spec: RunSpec = {
    runId,
    sessionId: "s",
    model: "fake-model",
    prompt: "do the thing",
    attachments: [],
    vision: false,
    reasoningEffort: null,
    webSearch: false,
    gatewayBaseUrl: gateway.baseUrl,
    maxTurns: 10,
    deadline: Date.now() + 60_000,
    callbackUrl: `${gateway.origin}/callback`,
    restored: false,
    ...overrides
  };
  mkdirSync(runDir(), { recursive: true });
  writeFileSync(join(runDir(), "run.json"), JSON.stringify(spec));
}

function events(): RunEvent[] {
  return readEventLog(join(runDir(), "events.jsonl"));
}

function run(turns: FakeTurn[], extra: Pick<RunnerOptions, "callbackToken" | "platformTools" | "confirmLocalTool" | "localDesktop"> = {}) {
  gateway.script(turns);
  return runOnce({ sessionDir, workDir, runId, apiKey: "xpl_run", callbackToken: "cb", ...extra });
}

async function waitFor(predicate: (log: RunEvent[]) => boolean): Promise<void> {
  for (let waited = 0; waited < 15_000; waited += 50) {
    if (predicate(existsSync(join(runDir(), "events.jsonl")) ? events() : [])) return;
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  throw new Error("timed out waiting for the run");
}

function transcriptRoles(): string[] {
  return readFileSync(join(sessionDir, "session.jsonl"), "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as { type: string; message?: { role: string } })
    .filter((entry) => entry.type === "message")
    .map((entry) => entry.message!.role);
}

function requestRoles(body: Record<string, unknown>): string[] {
  return (body.messages as { role: string }[]).map((message) => message.role);
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "exp-code-runner-"));
  sessionDir = join(root, "session");
  workDir = join(root, "work");
  mkdirSync(workDir, { recursive: true });
  gateway = await startFakeGateway();
});

afterEach(async () => {
  await gateway.close();
  await rm(root, { recursive: true, force: true });
});

describe("runner", () => {
  it("runs subagents in the run's process on the model a task names, and counts their cost", async () => {
    gateway.setModels([{ id: "fake-model" }, { id: "gemini-4-neon" }]);
    writeSpec();
    const confirmed: string[] = [];
    const status = await run(
      [
        { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Read hello.txt and say it", model: "neon" }] } }] },
        { calls: [{ name: "read", arguments: { path: "hello.txt" } }] },
        { text: "hello", cost: 0.01 },
        { text: "done" }
      ],
      { confirmLocalTool: async (name) => void confirmed.push(name) }
    );
    expect(status).toBe("complete");
    expect(gateway.completions().map((body) => body.model)).toEqual(["fake-model", "gemini-4-neon", "gemini-4-neon", "fake-model"]);
    // The subagent's tools go through the host's approval check like the run's own.
    expect(confirmed).toEqual(["subagent", "read"]);
    const end = events().find((event) => event.type === "tool_end" && event.name === "subagent") as { output: string; isError: boolean };
    expect(end.isError).toBe(false);
    expect(end.output).toMatch(/## Subagent 1: task 1 \(gemini-4-neon, done\)/);
    const runEnd = events().at(-1) as { type: string; costUsd: number };
    expect(runEnd.type).toBe("run_end");
    // Two run turns at the fake's default $0.001, two subagent calls ($0.001 and $0.01).
    expect(runEnd.costUsd).toBeCloseTo(0.013, 6);
    // Kept for a restarted runner, which recounts the run's cost from its turn events.
    const saved = JSON.parse(readFileSync(join(runDir(), "runner.json"), "utf8")) as { subagentCostUsd: number };
    expect(saved.subagentCostUsd).toBeCloseTo(0.011, 6);
  });

  it("stops at the supplied turn limit before asking the model again", async () => {
    writeSpec({ maxTurns: 1 });
    expect(await run([{ calls: [{ name: "read", arguments: { path: "example.txt" } }] }, { text: "extra turn" }])).toBe("limit");
    expect(gateway.completions()).toHaveLength(1);
    expect(events().at(-1)).toMatchObject({ type: "run_end", status: "limit" });
  });

  it("stops at the supplied deadline while a tool is running", async () => {
    writeSpec({ deadline: Date.now() });
    expect(await run([{ calls: [{ name: "bash", arguments: { command: "sleep 3" } }] }, { text: "extra turn" }])).toBe("limit");
    expect(events()).toContainEqual(expect.objectContaining({ type: "error", code: "run_limit" }));
    expect(gateway.completions()).toHaveLength(1);
  });

  it.each([{ maxTurns: undefined }, { deadline: undefined }])("refuses a sandbox run missing a required limit (%j)", async (limits) => {
    writeSpec(limits);
    expect(await run([])).toBe("error");
    expect(events()).toContainEqual(expect.objectContaining({ type: "error", code: "invalid_run_spec" }));
    expect(gateway.completions()).toHaveLength(0);
  });

  it("continues a desktop run when a shell command crosses 30 minutes even with limits in its saved spec", async () => {
    const elapsed = 31 * 60_000;
    vi.useFakeTimers({ toFake: ["Date", "setTimeout", "clearTimeout"], shouldAdvanceTime: true });
    try {
      writeSpec({ deadline: Date.now() + 30 * 60_000, maxTurns: 1 });
      const command = "touch started && while [ ! -f finish ]; do sleep 0.05; done && echo finished";
      const done = run([{ calls: [{ name: "bash", arguments: { command } }] }, { text: "Done." }], { localDesktop: true });
      try {
        await vi.waitFor(() => expect(existsSync(join(workDir, "started"))).toBe(true), { timeout: 10_000 });
        await vi.advanceTimersByTimeAsync(elapsed);
      } finally {
        writeFileSync(join(workDir, "finish"), "");
        await done;
      }
      expect(events()).toContainEqual(expect.objectContaining({ type: "tool_end", name: "bash", isError: false, output: expect.stringContaining("finished") }));
      const end = events().at(-1);
      expect(end).toMatchObject({ type: "run_end", status: "complete", turns: 2 });
      expect(end?.type === "run_end" && end.durationMs).toBeGreaterThanOrEqual(elapsed);
    } finally {
      vi.useRealTimers();
    }
  });

  it("marks a turn served on the user's own provider key, with that provider's list price", async () => {
    writeSpec();
    expect(await run([{ text: "Done.", cost: 0, byokListUsd: 0.0004 }])).toBe("complete");
    const turn = events().find((event) => event.type === "turn");
    expect(turn).toMatchObject({ costUsd: 0, byok: true, byokListUsd: 0.0004 });
  });

  it("puts recalled context before the user's message for the model only", async () => {
    writeSpec({ context: "Nova remembers: prefers short answers." });
    expect(await run([{ text: "Done." }])).toBe("complete");
    const user = (gateway.completions()[0]!.messages as { role: string; content: unknown }[]).find((message) => message.role === "user")!;
    const text = typeof user.content === "string" ? user.content : (user.content as { text?: string }[]).map((part) => part.text ?? "").join("");
    expect(text).toContain("<context>\nNova remembers: prefers short answers.\n</context>");
    expect(text.indexOf("<context>")).toBeLessThan(text.indexOf("do the thing"));
    expect(events().find((event) => event.type === "run_start")).toMatchObject({ prompt: "do the thing" });
  });

  it("marks a free turn with its list price", async () => {
    writeSpec();
    expect(await run([{ text: "Done.", cost: 0, listUsd: 0.003 }])).toBe("complete");
    const turn = events().find((event) => event.type === "turn");
    expect(turn).toMatchObject({ costUsd: 0, listUsd: 0.003 });
    expect(turn).not.toHaveProperty("byok");
  });

  it("logs a full run with ordered seqs, todo, files, usage, and the Pi session as transcript", async () => {
    writeSpec();
    const status = await run([
      { calls: [{ name: "todo_write", arguments: { todos: [{ content: "Write file", status: "in_progress" }, { content: "Report", status: "pending" }] } }] },
      { calls: [{ name: "write", arguments: { path: "out/report.md", content: "# Hi" } }] },
      { text: "Saved out/report.md.", cost: 0.25 }
    ]);
    expect(status).toBe("complete");
    const log = events();
    expect(log.map((event) => event.seq)).toEqual(log.map((_, index) => index + 1));
    expect(log[0]?.type).toBe("run_start");
    expect(log.at(-1)).toMatchObject({ type: "run_end", status: "complete", turns: 3 });
    expect(log.find((event) => event.type === "todo")).toMatchObject({ items: [{ content: "Write file", status: "in_progress" }, { content: "Report", status: "pending" }] });
    const turns = log.filter((event) => event.type === "turn");
    expect(turns).toHaveLength(3);
    // The gateway's settled cost is reported per turn and summed at the end.
    expect(turns.at(-1)).toMatchObject({ costUsd: 0.25, inputTokens: 50, outputTokens: 5 });
    expect((log.at(-1) as { costUsd: number }).costUsd).toBeCloseTo(0.252);
    expect(log.filter((event) => event.type === "files").at(-1)).toMatchObject({ files: [{ path: "out/report.md", size: 4 }] });
    expect(log.filter((event) => event.type === "text").map((event) => (event as { delta: string }).delta).join("")).toBe("Saved out/report.md.");
    expect(transcriptRoles()).toEqual(["system", "user", "assistant", "toolResult", "assistant", "toolResult", "assistant"]);
    const final = JSON.parse(readFileSync(join(runDir(), "status.json"), "utf8")) as RunStatus;
    expect(final).toMatchObject({ state: "complete", turns: 3, lastSeq: log.length });
    // The completion callback carries the bearer.
    const callback = gateway.requests.find((request) => request.path === "/callback");
    expect(callback?.headers.authorization).toBe("Bearer cb");
    expect(callback?.body).toEqual({ runId, status: "complete" });
  });

  it("applies a steering message mid-run and stops on request", async () => {
    writeSpec();
    const inbox = join(runDir(), "inbox.jsonl");
    const done = run([
      { calls: [{ name: "bash", arguments: { command: "sleep 1; echo first" } }] },
      { calls: [{ name: "bash", arguments: { command: "sleep 2; echo second" } }] },
      { text: "never reached", delayMs: 5_000 }
    ]);
    await waitFor((log) => log.some((event) => event.type === "tool_start"));
    appendFileSync(inbox, `${JSON.stringify({ type: "steer", text: "Also mention the date.", requestId: "r1" })}\n`);
    await waitFor((log) => log.filter((event) => event.type === "tool_start").length >= 2);
    appendFileSync(inbox, `${JSON.stringify({ type: "stop", requestId: "r2" })}\n`);
    expect(await done).toBe("aborted");
    const log = events();
    expect(log.filter((event) => event.type === "user_message")).toEqual([expect.objectContaining({ text: "Also mention the date.", requestId: "r1" })]);
    expect(JSON.stringify(gateway.completions()[1])).toContain("Also mention the date.");
    expect(log.at(-1)).toMatchObject({ type: "run_end", status: "aborted" });
  });

  it("ignores inbox commands whose requestId was already applied", async () => {
    writeSpec();
    const inbox = join(runDir(), "inbox.jsonl");
    const done = run([
      { calls: [{ name: "bash", arguments: { command: "sleep 1" } }] },
      { calls: [{ name: "bash", arguments: { command: "sleep 1" } }] },
      { text: "ok" }
    ]);
    await waitFor((log) => log.some((event) => event.type === "tool_start"));
    const steer = `${JSON.stringify({ type: "steer", text: "Use metric units.", requestId: "same" })}\n`;
    appendFileSync(inbox, steer + steer);
    await waitFor((log) => log.some((event) => event.type === "user_message"));
    appendFileSync(inbox, steer);
    expect(await done).toBe("complete");
    expect(events().filter((event) => event.type === "user_message")).toHaveLength(1);
    const lastRequest = JSON.stringify(gateway.completions().at(-1));
    expect(lastRequest.split("Use metric units.").length - 1).toBe(1);
  });

  it("ends a run on a question and carries it as an event", async () => {
    writeSpec();
    await run([{ calls: [{ name: "ask_user", arguments: { question: "Which quarter?", options: ["Q1", "Q2"] } }] }]);
    const log = events();
    expect(log.find((event) => event.type === "question")).toMatchObject({ question: "Which quarter?", options: ["Q1", "Q2"] });
    expect(log.at(-1)).toMatchObject({ type: "run_end", status: "complete", turns: 1 });
    expect(gateway.completions()).toHaveLength(1);
  });

  it("carries several questions asked at once on the question event", async () => {
    writeSpec();
    const questions = [{ question: "Which quarter?", options: ["Q1", "Q2"] }, { question: "Which regions?", options: ["EU", "US"], multiple: true }];
    await run([{ calls: [{ name: "ask_user", arguments: { questions } }] }]);
    const asked = events().find((event) => event.type === "question");
    expect(asked).toMatchObject({ question: "Which quarter?", options: ["Q1", "Q2"], questions });
    const single = events().filter((event) => event.type === "question");
    expect(single).toHaveLength(1);
  });

  it("does not acknowledge a message the run ends without sending, so the host keeps it", async () => {
    writeSpec();
    // Read before the agent starts working, so it waits for the end of the turn; a question then ends the run.
    appendFileSync(join(runDir(), "inbox.jsonl"), `${JSON.stringify({ type: "steer", text: "Use metric units.", requestId: "late" })}\n`);
    await run([{ calls: [{ name: "ask_user", arguments: { question: "Which quarter?", options: ["Q1", "Q2"] } }] }]);
    expect(events().filter((event) => event.type === "user_message")).toEqual([]);
    expect(JSON.stringify(gateway.completions())).not.toContain("Use metric units.");
  });

  it("does not acknowledge a steer the session refused when the run then ends without sending it", async () => {
    const refuse = vi.spyOn(AgentSession.prototype, "steer").mockRejectedValue(new Error("refused"));
    try {
      writeSpec();
      const done = run([
        { calls: [{ name: "bash", arguments: { command: "sleep 1; echo first" } }] },
        { calls: [{ name: "ask_user", arguments: { question: "Which quarter?", options: ["Q1", "Q2"] } }] },
      ]);
      await waitFor((log) => log.some((event) => event.type === "tool_start"));
      appendFileSync(join(runDir(), "inbox.jsonl"), `${JSON.stringify({ type: "steer", text: "Use metric units.", requestId: "refused" })}\n`);
      expect(await done).toBe("complete");
      expect(refuse).toHaveBeenCalled();
      expect(events().filter((event) => event.type === "user_message")).toEqual([]);
    } finally {
      refuse.mockRestore();
    }
  });

  it("acknowledges a late message when it is sent to the model", async () => {
    writeSpec();
    appendFileSync(join(runDir(), "inbox.jsonl"), `${JSON.stringify({ type: "steer", text: "Use metric units.", requestId: "late" })}\n`);
    expect(await run([{ text: "First." }, { text: "Metric it is." }])).toBe("complete");
    expect(events().filter((event) => event.type === "user_message")).toEqual([expect.objectContaining({ text: "Use metric units.", requestId: "late" })]);
    expect(JSON.stringify(gateway.completions().at(-1))).toContain("Use metric units.");
  });

  it("reports a gateway refusal with a code", async () => {
    writeSpec();
    const status = await run([{ status: 402, error: "Insufficient credits" }]);
    expect(status).toBe("error");
    expect(events().find((event) => event.type === "error")).toMatchObject({ code: "insufficient_credits" });
    expect(events().at(-1)).toMatchObject({ type: "run_end", status: "error" });
  });

  it("turns a refused model into plain words with a code", async () => {
    writeSpec();
    const status = await run([{ status: 403, error: "The requested model alias is not granted to this identity. GET /v1/models lists the model aliases available to this key." }]);
    expect(status).toBe("error");
    const error = events().find((event) => event.type === "error");
    expect(error).toMatchObject({ code: "model_unavailable" });
    expect(error && "message" in error ? error.message : "").toMatch(/^This model is not available to your account/);
  });

  it("tells the next run that a stopped request was cancelled", async () => {
    writeSpec({ prompt: "Run sleep 60" });
    const stopped = run([{ delayMs: 5_000, text: "never" }]);
    await waitFor((log) => log.some((event) => event.type === "run_start"));
    await new Promise((resolve) => setTimeout(resolve, 300));
    appendFileSync(join(runDir(), "inbox.jsonl"), `${JSON.stringify({ type: "stop" })}\n`);
    expect(await stopped).toBe("aborted");
    writeSpec({ prompt: "Just say ready" });
    expect(await run([{ text: "ready" }])).toBe("complete");
    const body = gateway.completions().at(-1)!;
    const messages = body.messages as { role: string; content: unknown }[];
    const users = messages.filter((message) => message.role === "user").map((message) => JSON.stringify(message.content));
    expect(users[0]).toContain("Run sleep 60");
    expect(users.at(-2)).toContain(STOPPED_NOTE.slice(1, 30));
    expect(users.at(-1)).toContain("Just say ready");
  });

  it("continues the Pi session on the next run, with seqs never reused", async () => {
    writeSpec();
    await run([{ text: "One." }]);
    writeSpec({ prompt: "and again" });
    await run([{ text: "Two." }]);
    expect(requestRoles(gateway.completions().at(-1)!)).toEqual(["system", "user", "assistant", "user"]);
    const seqs = events().map((event) => event.seq);
    expect(new Set(seqs).size).toBe(seqs.length);
    expect(seqs).toEqual(seqs.map((_, index) => index + 1));
  });

  it("gives the model the cowork prompt section and bundled skills", async () => {
    writeSpec();
    await run([{ text: "ok" }]);
    const system = JSON.stringify((gateway.completions()[0]?.messages as { content: unknown }[])[0]);
    expect(system).toContain("<cowork>");
    expect(system).toContain("You are exp-code, the coding and cowork agent made by Experiential");
    expect(system).not.toContain("running inside pi");
    for (const skill of ["docx", "xlsx", "pptx", "pdf", "charts", "data-analysis", "ci-runners-migration"]) expect(system).toContain(`<name>${skill}</name>`);
  });

  it("holds the conversation's instructions in the system prompt of every run, never in a user or assistant message", async () => {
    writeSpec({ instructions: "Ask one question at a time." });
    await run([{ text: "One." }]);
    writeSpec({ prompt: "and again", instructions: "Ask one question at a time." });
    await run([{ text: "Two." }]);
    const messages = gateway.completions().at(-1)!.messages as { role: string; content: unknown }[];
    expect(JSON.stringify(messages[0])).toContain("<conversation>");
    expect(JSON.stringify(messages[0])).toContain("Ask one question at a time.");
    // Only the system prompt carries them: no user, assistant or tool message repeats them, and
    // the model sees them exactly once.
    expect(messages.filter((message) => message.role !== "system").some((message) => JSON.stringify(message.content).includes("Ask one question at a time."))).toBe(false);
    expect(JSON.stringify(messages).split("Ask one question at a time.").length - 1).toBe(1);
  });

  it("adds no conversation section when a run carries no instructions", async () => {
    writeSpec();
    await run([{ text: "ok" }]);
    expect(JSON.stringify((gateway.completions()[0]?.messages as { content: unknown }[])[0])).not.toContain("<conversation>");
  });

  it("sends the chosen reasoning effort on every model call", async () => {
    writeSpec({ reasoningEffort: "low" });
    await run([{ text: "ok" }]);
    expect(gateway.completions()[0]?.reasoning_effort).toBe("low");
  });

  it("switches to the next backup model when the model is unavailable, and stays on it", async () => {
    writeSpec({ fallbackModels: ["backup-model", "fake-model", "last-model"] });
    const result = await run([{ status: 503, error: "upstream overloaded" }, { calls: [{ name: "bash", arguments: { command: "true" } }] }, { text: "Answered by the backup." }]);
    expect(result).toBe("complete");
    expect(gateway.completions().map((body) => body.model)).toEqual(["fake-model", "backup-model", "backup-model"]);
  }, 20_000);

  it("refreshes the prompt cache with the whole conversation and one output token, writing nothing", async () => {
    writeSpec();
    await run([{ text: "First answer." }]);
    const transcript = readFileSync(join(sessionDir, "session.jsonl"), "utf8");
    const warmDir = join(sessionDir, "runs", "warm-run");
    mkdirSync(warmDir, { recursive: true });
    writeFileSync(join(warmDir, "run.json"), readFileSync(join(runDir(), "run.json"), "utf8").replace(`"runId":"${runId}"`, '"runId":"warm-run","warm":true'));
    gateway.script([{ text: "x" }]);
    const status = await runOnce({ sessionDir, workDir, runId: "warm-run", apiKey: "xpl_run", callbackToken: "cb" });
    expect(status).toBe("complete");
    const warm = gateway.completions().at(-1)!;
    expect(warm.max_tokens ?? warm.max_completion_tokens).toBe(1);
    expect(JSON.stringify(warm.messages)).toContain("First answer.");
    expect(readFileSync(join(sessionDir, "session.jsonl"), "utf8")).toBe(transcript);
  });

  it("keeps its own model when it has no backup", async () => {
    writeSpec();
    await run([{ status: 503, error: "upstream overloaded" }, { text: "ok" }]);
    expect(gateway.completions().map((body) => body.model)).toEqual(["fake-model", "fake-model"]);
  }, 20_000);

  it("logs streamed reasoning as thinking events", async () => {
    writeSpec();
    await run([{ reasoning: "Checking divisors of 91.", text: "No." }]);
    const thinking = events()
      .filter((event) => event.type === "thinking")
      .map((event) => (event as { delta: string }).delta)
      .join("");
    expect(thinking).toBe("Checking divisors of 91.");
  });

  it("asks a reasoning model for its reasoning text and keeps it out of the answer", async () => {
    gateway.setModels([{ id: "fake-model", object: "model", created: 0, owned_by: "exp", supports_reasoning: true }]);
    writeSpec();
    await run([
      { reasoning: "I should look at the files first.", calls: [{ name: "bash", arguments: { command: "ls" } }] },
      { reasoning: "Nothing there, so the answer is short.", reasoningField: "reasoning_content", text: "The folder is empty." }
    ]);
    for (const body of gateway.completions()) {
      expect(body.include_reasoning).toBe(true);
      expect(body).not.toHaveProperty("reasoning_effort");
    }
    const sequence = events()
      .filter((event) => event.type === "thinking" || event.type === "text" || event.type === "tool_start")
      .map((event) => event.type);
    // One thinking block before the call, one before the answer, never interleaved with the text.
    expect(sequence.filter((type, i) => type !== sequence[i - 1])).toEqual(["thinking", "tool_start", "thinking", "text"]);
    const joined = (type: string) =>
      events()
        .filter((event) => event.type === type)
        .map((event) => (event as { delta: string }).delta)
        .join("");
    expect(joined("thinking")).toBe("I should look at the files first.Nothing there, so the answer is short.");
    expect(joined("text")).toBe("The folder is empty.");
  });

  it("asks a model the listing does not mark as reasoning for no reasoning text", async () => {
    writeSpec();
    await run([{ text: "ok" }]);
    expect(gateway.completions()[0]).not.toHaveProperty("include_reasoning");
  });

  it("reads a chosen effort as a reasoning model when the listing does not say", async () => {
    gateway.setModels([]);
    writeSpec({ reasoningEffort: "high" });
    await run([{ text: "ok" }]);
    expect(gateway.completions()[0]).toMatchObject({ reasoning_effort: "high", include_reasoning: true });
  });

  it("names the conversation and the run on every model call, never on the model listing", async () => {
    writeSpec({ sessionId: "conv-1" });
    await run([{ calls: [{ name: "todo_write", arguments: { todos: [{ content: "a", status: "pending" }] } }] }, { text: "ok" }]);
    const calls = gateway.requests.filter((request) => request.path === "/v1/chat/completions");
    expect(calls.length).toBe(2);
    for (const call of calls) {
      expect(call.headers["x-explabs-session-id"]).toBe("conv-1");
      expect(JSON.parse(String(call.headers["x-explabs-tags"]))).toEqual({ conversation: "conv-1", turn: runId });
    }
    for (const listing of gateway.requests.filter((request) => request.path === "/v1/models")) {
      expect(listing.headers["x-explabs-tags"]).toBeUndefined();
    }
  });

  it("exposes web_search only when the spec enables it", async () => {
    writeSpec({ webSearch: false });
    await run([{ text: "ok" }]);
    const names = (body: Record<string, unknown>) => ((body.tools as { function: { name: string } }[]) ?? []).map((tool) => tool.function.name);
    expect(names(gateway.completions()[0]!)).not.toContain("web_search");
    expect(names(gateway.completions()[0]!)).toEqual(expect.arrayContaining(["read", "bash", "edit", "write", "todo_write", "ask_user", "web_fetch"]));
    writeSpec({ webSearch: true });
    await run([{ text: "ok" }]);
    expect(names(gateway.completions()[1]!)).toContain("web_search");
  });

  it("keeps the Experiential platform tools off unless the host opts in", async () => {
    const names = (body: Record<string, unknown>) => ((body.tools as { function: { name: string } }[]) ?? []).map((tool) => tool.function.name);
    writeSpec();
    await run([{ text: "ok" }]);
    expect(names(gateway.completions()[0]!).filter((name) => name.startsWith("experiential_"))).toEqual([]);
    expect(JSON.stringify(gateway.completions()[0]?.messages)).not.toContain("experiential-traces");
    writeSpec();
    await run([{ text: "ok" }], { platformTools: true });
    expect(names(gateway.completions()[1]!)).toEqual(
      expect.arrayContaining(["experiential_search_requests", "experiential_get_request", "experiential_usage", "experiential_models", "experiential_evals"])
    );
    expect(JSON.stringify(gateway.completions()[1]?.messages)).toContain("experiential-traces");
  });

  it("pushes events in seq order with the bearer and flushes run_end before exit", async () => {
    const pushed: EventPushBody[] = [];
    gateway.onPost((request) => {
      if (request.path === "/events") pushed.push(request.body as EventPushBody);
      return { status: 200 };
    });
    writeSpec({ eventsUrl: `${gateway.origin}/events` });
    await run([{ text: "Hello." }], { callbackToken: "push-token" });
    const all = pushed.flatMap((batch) => batch.events);
    expect(all).toEqual(events());
    expect(pushed.every((batch) => batch.runId === runId)).toBe(true);
    expect(gateway.requests.find((request) => request.path === "/events")?.headers.authorization).toBe("Bearer push-token");
  });

  it("keeps the file log and stops pushing when the receiver says the run is gone", async () => {
    let calls = 0;
    gateway.onPost((request) => {
      if (request.path === "/events") calls += 1;
      return { status: request.path === "/events" ? 410 : 200 };
    });
    writeSpec({ eventsUrl: `${gateway.origin}/events` });
    await run([{ calls: [{ name: "todo_write", arguments: { todos: [{ content: "a", status: "pending" }] } }] }, { text: "done" }]);
    expect(calls).toBe(1);
    expect(events().at(-1)).toMatchObject({ type: "run_end", status: "complete" });
  });

  it("keeps a denied extension tool from publishing its task list", async () => {
    writeSpec();
    await run([{ calls: [{ name: "todo_write", arguments: { todos: [{ content: "Pending approval", status: "pending" }] } }] }, { text: "Done" }], {
      confirmLocalTool: async name => { expect(name).toBe("todo_write"); throw new Error("Tool use declined"); },
    });
    expect(events().some(event => event.type === "todo")).toBe(false);
    expect(events().find(event => event.type === "tool_end")).toMatchObject({ name: "todo_write", isError: true, output: expect.stringContaining("declined") });
  });

  it.each([false, true])("continues a crashed run, gates safe replay (denied: %s), and marks unsafe calls interrupted", async denied => {
    writeSpec();
    writeFileSync(join(workDir, "notes.txt"), "remember this\n");
    // A first runner that dies after the model asked for two tools: simulate with a run whose
    // log has run_start but no run_end, and a session ending in unanswered tool calls.
    await run([{ calls: [{ name: "read", arguments: { path: "notes.txt" } }, { name: "bash", arguments: { command: "echo hi > side-effect.txt" } }] }, { text: "ok" }]);
    const lines = readFileSync(join(sessionDir, "session.jsonl"), "utf8").split("\n").filter((line) => line.trim() !== "");
    const kept = lines.filter((line) => {
      const entry = JSON.parse(line) as { type: string; message?: { role: string } };
      return !(entry.type === "message" && (entry.message?.role === "toolResult" || (entry.message?.role === "assistant" && line.includes('"stop"'))));
    });
    writeFileSync(join(sessionDir, "session.jsonl"), `${kept.join("\n")}\n`);
    const log = readFileSync(join(runDir(), "events.jsonl"), "utf8").split("\n").filter((line) => line !== "" && !line.includes('"run_end"'));
    writeFileSync(join(runDir(), "events.jsonl"), `${log.join("\n")}\n`);
    saveState(join(runDir(), "runner.json"), { ...freshState(runId), promptDelivered: true });

    const confirmLocalTool = denied ? async (name: string) => { expect(name).toBe("read"); throw new Error("Replay declined"); } : undefined;
    expect(await run([{ text: "Recovered." }], { confirmLocalTool })).toBe("complete");
    const body = gateway.completions().at(-1)!;
    const messages = body.messages as { role: string; content: unknown; tool_call_id?: string }[];
    const toolResults = messages.filter((message) => message.role === "tool").map((message) => JSON.stringify(message.content));
    expect(toolResults[0]).toContain(denied ? "Replay declined" : "remember this");
    expect(toolResults[1]).toContain(INTERRUPTED_TOOL_TEXT.slice(0, 40));
    expect(JSON.stringify(messages.at(-1)?.content)).toContain(RESUME_NOTE.slice(1, 40));
    // One log, one run_start, one run_end; seqs keep climbing.
    const all = events();
    expect(all.filter((event) => event.type === "run_start")).toHaveLength(1);
    expect(all.filter((event) => event.type === "run_end")).toHaveLength(1);
    expect(all.map((event) => event.seq)).toEqual(all.map((_, index) => index + 1));
  });

  it("does not ask the model again when a crash came after the final answer", async () => {
    writeSpec();
    await run([{ text: "All done." }]);
    const log = readFileSync(join(runDir(), "events.jsonl"), "utf8").split("\n").filter((line) => line !== "" && !line.includes('"run_end"'));
    writeFileSync(join(runDir(), "events.jsonl"), `${log.join("\n")}\n`);
    saveState(join(runDir(), "runner.json"), { ...freshState(runId), promptDelivered: true });
    expect(await run([{ text: "should not be asked" }])).toBe("complete");
    expect(gateway.completions()).toHaveLength(1);
    expect(events().filter((event) => event.type === "run_end")).toHaveLength(1);
  });

  it("counts a model call interrupted by a crash as a retry and gives up past the cap", async () => {
    writeSpec();
    writeFileSync(join(runDir(), "events.jsonl"), `${JSON.stringify({ seq: 1, ts: 1, type: "run_start", runId, model: "fake-model", prompt: "p", attachments: [], restored: false })}\n`);
    saveState(join(runDir(), "runner.json"), { ...freshState(runId), modelInFlight: true, interruptedModelCalls: 3 });
    expect(await run([{ text: "never" }])).toBe("error");
    expect(events().find((event) => event.type === "error")).toMatchObject({ code: "interrupted" });
    expect(gateway.completions()).toHaveLength(0);
  });

  it("ends a run that keeps restarting", async () => {
    writeSpec();
    writeFileSync(join(runDir(), "events.jsonl"), `${JSON.stringify({ seq: 1, ts: 1, type: "run_start", runId, model: "fake-model", prompt: "p", attachments: [], restored: false })}\n`);
    saveState(join(runDir(), "runner.json"), { ...freshState(runId), restarts: 5 });
    expect(await run([{ text: "never" }])).toBe("error");
    expect(events().find((event) => event.type === "error")).toMatchObject({ code: "restart_limit" });
    expect(events().at(-1)).toMatchObject({ type: "run_end", status: "error" });
  });
});

describe("media tool events", () => {
  const image = { kind: "image", path: "generated/a.png", mimeType: "image/png", bytes: 10, model: "m" };
  it("carries a media tool's files on tool_end, never on a failure or a malformed entry", () => {
    expect(mediaOf({ details: { media: [image, { kind: "svg", path: "x" }] } }, false)).toEqual({ media: [image] });
    expect(mediaOf({ details: { media: [image] } }, true)).toEqual({});
    expect(mediaOf({ details: { query: "q" } }, false)).toEqual({});
    expect(mediaOf(undefined, false)).toEqual({});
  });

  it("carries a media job's progress on tool_update", () => {
    expect(toolProgress({ details: { progress: { status: "in_progress", percent: 41.6 } } })).toEqual({ status: "in_progress", percent: 42 });
    expect(toolProgress({ details: { progress: { status: "done", percent: 1 } } })).toBeUndefined();
    expect(toolProgress({ content: [] })).toBeUndefined();
  });
});

it("reports what each delegated task cost, by the agent it ran as", () => {
  expect(subagentSpend([
    { agent: "orin", model: "experiential-small", usage: { costUsd: 0.02 } },
    { model: "experiential-large", usage: { costUsd: 0.01 } },
    { agent: "wren", model: "m", usage: { costUsd: 0 } },
    null, { agent: "x", usage: { costUsd: 1 } },
  ])).toEqual([{ agent: "orin", model: "experiential-small", costUsd: 0.02 }, { model: "experiential-large", costUsd: 0.01 }]);
  expect(subagentSpend(undefined)).toEqual([]);
});
