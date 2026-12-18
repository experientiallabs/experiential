import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { CrewBot, CrewChannel } from "../../shared.js";
import { CrewHolds, holdDirective, MAX_HELD_MESSAGES } from "./holds.js";

const nova = { id: randomUUID(), name: "Nova" }, orin = { id: randomUUID(), name: "Orin Gray" };
const members = [nova, orin];
let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "crew-holds-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

describe("hold directives", () => {
  it("holds members named next to a stop word, and releases members named without one", () => {
    expect(holdDirective("@orin-gray stop", members)).toEqual({ hold: [orin.id], release: [] });
    expect(holdDirective("please stop, @nova and @orin-gray", members)).toEqual({ hold: [nova.id, orin.id], release: [] });
    expect(holdDirective("@nova what's next? we should stop the old build next week", members)).toEqual({ hold: [], release: [nova.id] });
    expect(holdDirective("@everyone halt", members)).toEqual({ hold: "all", release: [] });
    expect(holdDirective("@everyone, status?", members)).toEqual({ hold: [], release: "all" });
    expect(holdDirective("resume all please", members)).toEqual({ hold: [], release: "all" });
    expect(holdDirective("resume the plan from yesterday", members)).toEqual({ hold: [], release: [] });
    expect(holdDirective("@nova arrête", members)).toEqual({ hold: [nova.id], release: [] });
  });
});

describe("Crew holds", () => {
  const channel = { id: randomUUID(), name: "Launch" } as CrewChannel;
  const bots = members as CrewBot[];
  it("remembers what a stopped member missed and replays it once on release, across a restart", async () => {
    const holds = new CrewHolds(root);
    holds.directive(channel, bots, "@orin-gray stop");
    expect([...holds.held(channel.id)]).toEqual([orin.id]);
    holds.directive(channel, bots, "Ship the landing page");
    for (let index = 0; index < MAX_HELD_MESSAGES + 3; index += 1) holds.directive(channel, bots, `note ${index}`);
    expect(holds.list(channel.id)[0]!.messages).toHaveLength(MAX_HELD_MESSAGES);
    await holds.saved();
    const reopened = new CrewHolds(root);
    await reopened.load();
    expect([...reopened.held(channel.id)]).toEqual([orin.id]);
    reopened.directive(channel, bots, "@orin-gray you are back");
    expect(reopened.held(channel.id).size).toBe(0);
    expect(reopened.replay(channel.id, orin.id)).toContain("note 22");
    expect(reopened.replay(channel.id, orin.id)).toBeNull();
    await reopened.saved();
  });

  it("stops and resumes a member by hand", async () => {
    const holds = new CrewHolds(root);
    holds.set(channel.id, nova.id, true);
    expect(holds.list(channel.id)).toMatchObject([{ botId: nova.id, messages: [] }]);
    holds.set(channel.id, nova.id, false);
    expect(holds.list(channel.id)).toEqual([]);
    expect(() => holds.set(channel.id, "x", true)).toThrow(/Invalid/);
    await holds.saved();
  });
});
