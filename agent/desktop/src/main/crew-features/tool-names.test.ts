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

// The speaker leads a department, so features that add tools for department members list them too.
const department = { id: "d1", name: "Research", color: null, chiefId: lead.id, botIds: [lead.id, mate.id], instructions: "", defaults: {}, order: 0 };
const files: Record<string, unknown> = { "departments.json": { version: 1, departments: [department] } };

function context(id: string): CrewFeatureContext {
  // Any app service a tools() call reaches answers empty; tools are listed, never run, here.
  const app = new Proxy({}, { get: () => new Proxy(() => undefined, { get: () => () => undefined, apply: () => undefined }) });
  return {
    ...unusedContext(), app: app as CrewFeatureContext["app"],
    id, dataDir: "/tmp/crew-tool-names", readJson: async <T>(file: string, fallback: T) => (file in files ? structuredClone(files[file]) as T : fallback), writeJson: async () => {},
    roster: () => roster, chatFor: () => null, setExtension: async () => {}, emit: () => {}, send: async () => { throw new Error("unused"); },
  };
}

const plans: [string, CrewRunPlan][] = [
  ["bot", { chat: { kind: "bot", id: lead.id }, conversationId: lead.conversationId, prompt: "hi", speaker: lead, teammates: [] }],
  ["channel", { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, prompt: "hi", speaker: lead, channel, teammates: [mate] }],
];

it.each(plans)("no two shipped features offer the same tool name (%s run)", async (_kind, plan) => {
  const owner = new Map<string, string>();
  const clashes: string[] = [];
  for (const feature of crewFeatures) {
    let offered;
    const ctx = context(feature.id);
    // Departments list a member's tools from what they read at start; other features start nothing here.
    if (feature.id === "departments") await feature.onReady?.(ctx);
    // A feature that cannot list its tools here would hide a clash, so that fails too.
    try { offered = feature.tools?.(plan, ctx) ?? []; } catch (error) { clashes.push(`${feature.id} could not list its tools: ${String(error)}`); continue; }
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
