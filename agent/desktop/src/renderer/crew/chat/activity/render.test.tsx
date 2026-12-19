import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { CrewBot, Turn } from "../../../../shared.js";
import { TurnEnding } from "../ending/TurnEnding.js";
import { done, end, events, fail, run, say, tool } from "./fixtures.js";
import { PresenceLine } from "./PresenceLine.js";
import { TurnActivity } from "./TurnActivity.js";
import { botFields } from "../../../../crew-bot.fixture.js";

const bot = (name: string): CrewBot => ({ id: name, name, role: "Writer", personality: "", model: "m1", color: "green", avatar: { kind: "initial" },
  pinned: false, hidden: false, unread: false, conversationId: "c", createdAt: 0, ...botFields(), extensions: {} });
const nova = bot("Nova");
const turn = (...bodies: Parameters<typeof events>[0]): Turn => ({ id: "r", index: 0, events: events(bodies) });
const noop = () => {};
const ending = (t: Turn, latest = true, laterMessages = false) => renderToStaticMarkup(<TurnEnding turn={t} latest={latest} laterMessages={laterMessages}
  speakerName="Nova" retry={noop} switchModel={noop} models={[{ id: "m1" }, { id: "m2", name: "Model Two" }]} openCredits={noop} />);
const retries = (html: string) => html.match(/>Retry</g)?.length ?? 0;

describe("TurnActivity", () => {
  const finished = turn(run(), { type: "todo", items: [{ content: "Look", status: "completed" }, { content: "Fix", status: "completed" }] },
    say("Looking first."), tool("1", "read", { path: "src/app.ts" }), done("1", "read"), tool("2", "edit", { path: "notes.md" }), done("2", "edit"),
    tool("3", "hello_wave", {}), done("3", "hello_wave"), say("Done."), end("complete"));
  it("folds a finished turn's steps under Worked for, with friendly names and the plan", () => {
    const html = renderToStaticMarkup(<TurnActivity turn={finished} running={false} speaker={nova} bots={[nova]} queuedCount={0} hiddenTools={new Set(["hello_wave"])} />);
    expect(html).toContain("Nova&#x27;s plan");
    expect(html).toContain("2 of 2 steps");
    expect(html).toContain("Worked for 10s");
    expect(html).toContain("· 2 steps");
    expect(html).toContain("1 file changed");
    expect(html).toContain("Read src/app.ts");
    expect(html).toContain("Edited notes.md");
    expect(html).not.toContain("hello_wave");
    expect(html).toContain("Show progress messages");
    expect(html).not.toContain("Done.");
  });
  it("shows a live list while running and hand-offs by teammate", () => {
    const ana = bot("Ana");
    const live = turn(run(), tool("s", "subagent", { tasks: [{ agent: "ana", task: "Draft the intro" }] }), tool("1", "bash", { command: "npm test" }));
    const html = renderToStaticMarkup(<TurnActivity turn={live} running speaker={nova} bots={[nova, ana]} queuedCount={0} />);
    expect(html).toContain("aria-label=\"Nova is working\"");
    expect(html).toContain("Running a command");
    expect(html).not.toContain(">Running<");
    expect(html).toContain("aria-label=\"Handed to Ana\"");
    expect(html).toContain("Draft the intro");
  });
  it("renders nothing for a plain reply", () => {
    expect(renderToStaticMarkup(<TurnActivity turn={turn(run(), say("hi"), end("complete"))} running={false} speaker={nova} bots={[]} queuedCount={0} />)).toBe("");
  });
});

describe("PresenceLine", () => {
  it("shows what the bot is doing until the step card takes over, and never the queue", () => {
    const working = turn(run(), tool("1", "write", { path: "notes.md" }));
    const html = renderToStaticMarkup(<PresenceLine turn={working} speaker={nova} running />);
    expect(html).toContain("Writing notes.md");
    expect(html).not.toContain("Next:");
    expect(renderToStaticMarkup(<PresenceLine turn={working} speaker={nova} running stepsShown />)).toBe("");
    expect(renderToStaticMarkup(<PresenceLine turn={turn(run())} speaker={nova} running stepsShown />)).toContain("Thinking it through");
    expect(renderToStaticMarkup(<PresenceLine turn={turn(run())} speaker={nova} running={false} />)).toBe("");
  });
});

describe("TurnEnding", () => {
  const failed = turn(run(), fail("500 Internal Server Error"), end("error"));
  it("shows exactly one Retry on the latest failure, and none on older ones", () => {
    const html = ending(failed);
    expect(retries(html)).toBe(1);
    expect(html).toContain("Details");
    expect(html).toContain("role=\"alert\"");
    expect(retries(ending(failed, true, true))).toBe(0);
    expect(retries(ending(failed, false))).toBe(0);
    expect(ending(failed, false)).not.toContain("role=\"alert\"");
  });
  it("is calm for a stop and offers the fixes", () => {
    const stopped = ending(turn(run(), end("aborted")));
    expect(stopped).toContain("You stopped this.");
    expect(stopped).toContain("data-tone=\"quiet\"");
    expect(retries(stopped)).toBe(1);
    expect(ending(turn(run(), fail("402 no", "insufficient_credits"), end("error")))).toContain("Open Credits");
    expect(ending(turn(run(), fail("nope", "model_unavailable"), end("error")))).toContain("Switch model");
    expect(ending(turn(run(), say("a"), { type: "turn", model: "m1", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0, durationMs: 1, stopReason: "length" }, end("complete"))))
      .toContain("Nova reached its maximum length for one reply. Ask it to continue.");
    expect(ending(turn(run(), say("hi"), end("complete")))).toBe("");
  });
  it("offers a scheduled retry for a rate limit with a reset time", () => {
    const html = ending(turn(run(), fail("429 rate limited (until 23:59)", "rate_limited"), end("error")));
    expect(html).toContain("Try again at");
    expect(retries(html)).toBe(0);
  });
});
