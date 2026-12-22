import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FollowUps, type FollowUpHost } from "./follow-ups.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "follow-ups-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

function host(working = new Set<string>()) {
  const started: { id: string; text: string; model: string }[] = [];
  const steered: { id: string; text: string }[] = [];
  const problems: string[] = [];
  let fail: string | null = null;
  const value: FollowUpHost = {
    isWorking: (id) => working.has(id),
    steer: async (id, text) => { if (!working.has(id)) return false; steered.push({ id, text }); return true; },
    start: async (id, text, model) => { if (fail) throw new Error(fail); started.push({ id, text, model }); working.add(id); },
    changed: () => {}, report: (problem) => problems.push(problem),
  };
  return { value, working, started, steered, problems, failWith: (problem: string | null) => { fail = problem; } };
}
const settle = () => new Promise((resolve) => setTimeout(resolve, 10));

describe("FollowUps", () => {
  it("waits for the turn, then starts consecutive follow-ups together as one turn", async () => {
    const fake = host(new Set(["c1"]));
    const queue = new FollowUps(join(root, "f.json"), fake.value);
    await queue.add("c1", "Then a tweet", "m");
    await queue.add("c1", "And a title", "m");
    await settle();
    expect(fake.started).toEqual([]);
    fake.working.delete("c1");
    queue.ended("c1", "complete");
    await vi.waitFor(() => expect(fake.started).toEqual([{ id: "c1", text: "Then a tweet\n\nAnd a title", model: "m" }]));
    expect(queue.list()).toEqual([]);
  });

  it("starts a follow-up with another model as its own turn", async () => {
    const fake = host(new Set(["c1"]));
    const queue = new FollowUps(join(root, "f.json"), fake.value);
    await queue.add("c1", "one", "m");
    await queue.add("c1", "two", "other");
    fake.working.delete("c1");
    queue.ended("c1", "complete");
    await vi.waitFor(() => expect(fake.started).toEqual([{ id: "c1", text: "one", model: "m" }]));
    expect(queue.list().map((item) => item.text)).toEqual(["two"]);
  });

  it("never joins follow-ups past the longest message a turn takes", async () => {
    const fake = host(new Set(["c1"]));
    const queue = new FollowUps(join(root, "f.json"), fake.value);
    await queue.add("c1", "a".repeat(60_000), "m");
    await queue.add("c1", "b".repeat(60_000), "m");
    fake.working.delete("c1");
    queue.ended("c1", "complete");
    await vi.waitFor(() => expect(fake.started).toHaveLength(1));
    expect(fake.started[0]!.text).toBe("a".repeat(60_000));
    expect(queue.list().map((item) => item.text.length)).toEqual([60_000]);
  });

  it("holds later follow-ups behind one that could not start", async () => {
    const fake = host(new Set(["c1"]));
    const queue = new FollowUps(join(root, "f.json"), fake.value);
    await queue.add("c1", "First, create the draft", "m");
    await queue.add("c1", "Then publish that draft", "other");
    fake.failWith("The gateway is unavailable.");
    fake.working.delete("c1");
    queue.ended("c1", "complete");
    await vi.waitFor(() => expect(queue.list().map((item) => item.reason)).toEqual(["failed", "busy"]));
    fake.failWith(null);
    queue.ended("c2", "complete");
    await settle();
    expect(fake.started).toEqual([]);
    // Removing the failed one lets the next go.
    await queue.remove(queue.list()[0]!.id);
    await vi.waitFor(() => expect(fake.started).toEqual([{ id: "c1", text: "Then publish that draft", model: "other" }]));
  });

  it("holds the queue after Stop until the person lets it go on", async () => {
    const fake = host(new Set(["c1"]));
    const queue = new FollowUps(join(root, "f.json"), fake.value);
    await queue.add("c1", "after", "m");
    fake.working.delete("c1");
    queue.ended("c1", "aborted");
    await settle();
    expect(fake.started).toEqual([]);
    expect(queue.list()[0]!.reason).toBe("stopped");
    await queue.resume("c1");
    expect(fake.started).toEqual([{ id: "c1", text: "after", model: "m" }]);
  });

  it("sends a waiting message into the running turn on request", async () => {
    const fake = host(new Set(["c1"]));
    const queue = new FollowUps(join(root, "f.json"), fake.value);
    const item = await queue.add("c1", "faster please", "m");
    await queue.steer(item.id);
    expect(fake.steered).toEqual([{ id: "c1", text: "faster please" }]);
    expect(queue.list()).toEqual([]);
  });

  it("starts a message once when its turn ends while it is being sent into that turn", async () => {
    const fake = host(new Set(["c1"]));
    let answer!: (delivered: boolean) => void;
    fake.value.steer = () => new Promise<boolean>((resolve) => { answer = resolve; });
    const queue = new FollowUps(join(root, "f.json"), fake.value);
    const item = await queue.add("c1", "Only src, please", "m");
    const sending = queue.steer(item.id);
    await settle();
    // The turn ends without reading it: the drain must not start it while the send is unanswered.
    fake.working.delete("c1");
    queue.ended("c1", "complete");
    await settle();
    expect(fake.started).toEqual([]);
    answer(false);
    await sending;
    await vi.waitFor(() => expect(fake.started).toEqual([{ id: "c1", text: "Only src, please", model: "m" }]));
    await settle();
    expect(fake.started).toHaveLength(1);
    expect(queue.list()).toEqual([]);
  });

  it("never starts a message removed while it was being sent into the turn", async () => {
    const fake = host(new Set(["c1"]));
    let answer!: (delivered: boolean) => void;
    fake.value.steer = () => new Promise<boolean>((resolve) => { answer = resolve; });
    const queue = new FollowUps(join(root, "f.json"), fake.value);
    const item = await queue.add("c1", "Only src, please", "m");
    const sending = queue.steer(item.id);
    await settle();
    await queue.remove(item.id);
    fake.working.delete("c1");
    answer(false);
    await sending;
    await settle();
    expect(fake.started).toEqual([]);
    expect(queue.list()).toEqual([]);
  });

  it("keeps the queue stopped when the person stops the turn while a message is being sent into it", async () => {
    const fake = host(new Set(["c1"]));
    let answer!: (delivered: boolean) => void;
    fake.value.steer = () => new Promise<boolean>((resolve) => { answer = resolve; });
    const queue = new FollowUps(join(root, "f.json"), fake.value);
    const item = await queue.add("c1", "Only src, please", "m");
    const sending = queue.steer(item.id);
    await settle();
    fake.working.delete("c1");
    answer(false);
    queue.ended("c1", "aborted");
    await sending;
    await settle();
    expect(fake.started).toEqual([]);
    expect(queue.list().map((entry) => entry.reason)).toEqual(["stopped"]);
  });

  it("keeps a follow-up that could not start, with its problem, and survives a restart", async () => {
    const fake = host(new Set(["c1"]));
    const file = join(root, "f.json");
    const queue = new FollowUps(file, fake.value);
    await queue.add("c1", "late", "m");
    fake.failWith("The gateway is unavailable.");
    fake.working.delete("c1");
    queue.ended("c1", "complete");
    await vi.waitFor(() => expect(queue.list()).toMatchObject([{ text: "late", reason: "failed", problem: "The gateway is unavailable." }]));
    await vi.waitFor(() => expect(fake.problems).toEqual(["A queued message could not start: The gateway is unavailable."]));
    const reloaded = new FollowUps(file, host().value);
    await reloaded.load();
    expect(reloaded.list()).toMatchObject([{ text: "late", reason: "failed" }]);
  });

  it("refuses empty messages and forgets a deleted conversation's follow-ups", async () => {
    const queue = new FollowUps(join(root, "f.json"), host(new Set(["c1"])).value);
    await expect(queue.add("c1", "  ", "m")).rejects.toThrow("Write a message to queue.");
    await queue.add("c1", "kept?", "m");
    await queue.forget("c1");
    expect(queue.list()).toEqual([]);
  });
});
