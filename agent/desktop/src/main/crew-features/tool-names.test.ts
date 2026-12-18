import { expect, it } from "vitest";
import type { CrewBot, CrewChannel, CrewRoster } from "../../shared.js";
import type { CrewRunPlan } from "../crew.js";
import { unusedContext } from "./context.fixture.js";
import { toolProblem } from "./host.js";
import { crewFeatures } from "./index.js";
import type { CrewFeatureContext } from "./types.js";

// Two features offering one tool name stop every run (`CrewFeatureHost.extend` refuses the run), so the
// shipped registry is checked here, for a bot's run and for a channel lead's run with teammates.
const bot = (id: string, name: string): CrewBot => ({
  id, name, role: "", personality: "", model: "m", color: "green", conversationId: `c-${id}`, extensions: {},
} as unknown as CrewBot);
const lead = bot("b1", "Nova"), mate = bot("b2", "Orin");
const channel = { id: "ch1", name: "Launch", leadId: lead.id, memberIds: [mate.id], responder: "lead", conversationId: "c-ch1", extensions: {} } as unknown as CrewChannel;
const roster: CrewRoster = { bots: [lead, mate], channels: [channel] };

function context(id: string): CrewFeatureContext {
  // Any app service a tools() call reaches answers empty; tools are listed, never run, here.
  const app = new Proxy({}, { get: () => new Proxy(() => undefined, { get: () => () => undefined, apply: () => undefined }) });
  return {
    ...unusedContext(), app: app as CrewFeatureContext["app"],
    id, dataDir: "/tmp/crew-tool-names", readJson: async (_file, fallback) => fallback, writeJson: async () => {},
    roster: () => roster, chatFor: () => null, setExtension: async () => {}, emit: () => {}, send: async () => { throw new Error("unused"); },
  };
}

const plans: [string, CrewRunPlan][] = [
  ["bot", { chat: { kind: "bot", id: lead.id }, conversationId: lead.conversationId, prompt: "hi", speaker: lead, teammates: [] }],
  ["channel", { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, prompt: "hi", speaker: lead, channel, teammates: [mate] }],
];

it.each(plans)("no two shipped features offer the same tool name (%s run)", (_kind, plan) => {
  const owner = new Map<string, string>();
  const clashes: string[] = [];
  for (const feature of crewFeatures) {
    let offered;
    // A feature that cannot list its tools here would hide a clash, so that fails too.
    try { offered = feature.tools?.(plan, context(feature.id)) ?? []; } catch (error) { clashes.push(`${feature.id} could not list its tools: ${String(error)}`); continue; }
    for (const tool of offered) {
      const problem = toolProblem(tool.name);
      if (problem) clashes.push(`${feature.id}: ${tool.name} ${problem}`);
      const first = owner.get(tool.name);
      if (first) clashes.push(`${tool.name}: ${first} and ${feature.id}`);
      else owner.set(tool.name, feature.id);
    }
  }
  expect(clashes).toEqual([]);
  expect(owner.size).toBeGreaterThan(10);
});
