import { readFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { currentRun, EventLog, readEventLog, TEXT_FLUSH_MS } from "./event-log.js";
import type { RunEvent } from "./protocol.js";

let dir: string;
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "exp-code-log-"));
});
afterEach(() => rm(dir, { recursive: true, force: true }));

describe("EventLog", () => {
  it("keeps credential-shaped text out of the file and the listeners, as valid JSON", () => {
    const path = join(dir, "events.jsonl");
    const token = `ghp_${"a".repeat(36)}`;
    const aws = "AKIAABCDEFGHIJKLMNOP";
    const seen: RunEvent[] = [];
    const log = new EventLog(path);
    log.onWritten((event) => seen.push(event));
    log.emit({ type: "tool_end", id: "t1", name: "bash", isError: false, output: `token ${token} and "${aws}"`, durationMs: 1 });
    log.emit({ type: "error", message: `failed with Bearer ${"x".repeat(30)}` });
    // A token on a line of its own, and a private key, are caught inside multi-line output too.
    log.emit({ type: "tool_end", id: "t2", name: "bash", isError: false, output: `token:\n${token}\n-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----`, durationMs: 1 });
    const raw = readFileSync(path, "utf8");
    expect(raw).not.toContain(token);
    expect(raw).not.toContain(aws);
    expect(raw).not.toContain("x".repeat(30));
    expect(readEventLog(path)).toHaveLength(3);
    expect(raw).not.toContain("PRIVATE KEY");
    expect(JSON.stringify(seen)).not.toContain(token);
    expect(seen[0]).toMatchObject({ type: "tool_end", output: 'token [secret removed] and "[secret removed]"' });
  });


  it("writes to the file before listeners see an event and continues seqs across instances", () => {
    const path = join(dir, "events.jsonl");
    const seen: number[] = [];
    const log = new EventLog(path, () => 7);
    log.onWritten((event) => seen.push(readEventLog(path).filter((written) => written.seq === event.seq).length));
    log.emit({ type: "error", message: "a" });
    log.emit({ type: "error", message: "b" });
    expect(seen).toEqual([1, 1]);
    const again = new EventLog(path);
    again.emit({ type: "error", message: "c" });
    expect(readEventLog(path).map((event) => event.seq)).toEqual([1, 2, 3]);
  });

  it("coalesces text and flushes on a different event type or after the interval", async () => {
    const path = join(dir, "events.jsonl");
    const log = new EventLog(path);
    log.emit({ type: "text", delta: "Hel" });
    log.emit({ type: "text", delta: "lo" });
    log.emit({ type: "thinking", delta: "hm" });
    log.emit({ type: "error", message: "x" });
    log.emit({ type: "text", delta: "!" });
    await new Promise((resolve) => setTimeout(resolve, TEXT_FLUSH_MS + 50));
    expect(readEventLog(path).map((event) => [event.type, "delta" in event ? event.delta : ""])).toEqual([
      ["text", "Hello"],
      ["thinking", "hm"],
      ["error", ""],
      ["text", "!"]
    ]);
  });

  it("redacts a credential a stream splits across text and thinking flushes", async () => {
    const path = join(dir, "events.jsonl");
    const flush = () => new Promise((resolve) => setTimeout(resolve, TEXT_FLUSH_MS + 30));
    const token = `sk-${"A1b2C3d4".repeat(4)}`;
    const thought = `ghp_${"z".repeat(36)}`;
    const log = new EventLog(path);
    log.emit({ type: "text", delta: `Your key is ${token.slice(0, 6)}` });
    await flush();
    log.emit({ type: "thinking", delta: `I saw ${thought.slice(0, 10)}` });
    await flush();
    log.emit({ type: "text", delta: `${token.slice(6)} and that is all.` });
    await flush();
    log.emit({ type: "thinking", delta: `${thought.slice(10)} too` });
    log.emit({ type: "text", delta: " Bearer " });
    await flush();
    log.emit({ type: "text", delta: `${"q".repeat(30)} done` });
    log.emit({ type: "error", message: "end" });
    const events = readEventLog(path);
    const joined = (type: string) => events.flatMap((event) => (event.type === type && "delta" in event ? [event.delta] : [])).join("");
    expect(joined("text")).toBe("Your key is [secret removed] and that is all. [secret removed] done");
    expect(joined("thinking")).toBe("I saw [secret removed] too");
    expect(readFileSync(path, "utf8")).not.toMatch(/sk-A1|ghp_z|q{20}/);
    // Nothing is held past the end of the stream: the text was all written before the next event.
    expect(events.at(-1)?.type).toBe("error");
  });

  it("writes a held tail when the text stream ends at flushText", async () => {
    const path = join(dir, "events.jsonl");
    const log = new EventLog(path);
    log.emit({ type: "text", delta: "ends with a word" });
    await new Promise((resolve) => setTimeout(resolve, TEXT_FLUSH_MS + 30));
    log.flushText();
    expect(readEventLog(path).map((event) => ("delta" in event ? event.delta : "")).join("")).toBe("ends with a word");
  });

  it("finds the current run and whether it ended", () => {
    const start = (seq: number): RunEvent => ({ seq, ts: 0, type: "run_start", runId: "r", model: "m", prompt: "p", attachments: [], restored: false });
    const end = (seq: number): RunEvent => ({ seq, ts: 0, type: "run_end", status: "complete", turns: 0, costUsd: 0, durationMs: 0 });
    expect(currentRun([start(1), end(2)])).toMatchObject({ started: true, ended: true });
    expect(currentRun([start(1), end(2), start(3)])).toMatchObject({ started: true, ended: false, events: [start(3)] });
    expect(currentRun([])).toMatchObject({ started: false, ended: false });
  });
});
