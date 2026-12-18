import { expect, it } from "vitest";
import type { HandOff } from "../../../../crew-departments.js";
import type { DesktopState, RunEvent } from "../../../../shared.js";
import { mapEdges } from "./MapEdges.js";

const hand = (id: string, fromId: string, toId: string, at: number, state: HandOff["state"] = "done"): HandOff => ({ id, fromId, toId, task: "t", at, state, endedAt: at });
const empty = { channel: undefined, turns: [], state: { active: [] } as unknown as DesktopState, roster: { bots: [], channels: [] } };

it("keeps the latest recent hand-off per pair, newest first, and drops old finished ones", () => {
  const now = 100 * 3_600_000;
  const edges = mapEdges([hand("1", "a", "b", now - 50 * 3_600_000), hand("2", "a", "b", now - 1000), hand("3", "b", "c", now - 10, "working")], empty, now);
  expect(edges.map((edge) => edge.key)).toEqual(["3", "2"]);
});

it("draws a running channel's delegations from its lead", () => {
  const bots = [{ id: "lead", name: "Nova" }, { id: "w", name: "Wren" }] as never;
  const events = [{ seq: 1, ts: 5, type: "tool_start", id: "c1", name: "subagent", args: { tasks: [{ task: "write", agent: "wren" }] } }] as RunEvent[];
  const edges = mapEdges([], { channel: { leadId: "lead", conversationId: "conv" } as never, turns: [{ id: "run", index: 0, events }],
    state: { active: [{ conversationId: "conv", runId: "run" }] } as unknown as DesktopState, roster: { bots, channels: [] } }, 10);
  expect(edges).toEqual([expect.objectContaining({ fromId: "lead", toId: "w", state: "working", task: "write" })]);
});
