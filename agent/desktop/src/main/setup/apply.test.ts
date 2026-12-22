import { describe, expect, it } from "vitest";
import { applyBundle, freeName, type SetupTarget } from "./apply.js";
import { planOf, type Existing } from "./plan.js";
import { emptyBundle, type SetupBundle } from "./types.js";

function bundle(): SetupBundle {
  const value = emptyBundle({ kind: "file", name: "x" });
  value.person = "I bake.";
  value.instructions.push({ origin: "~/.claude/CLAUDE.md", text: "Be brief." });
  value.bots.push({ name: "Nova", role: "Research", personality: "Finds sources.", connectors: ["docs"], memory: { main: "- one", topics: [] } },
    { name: "Orin", role: "Code", personality: "Writes code.", connectors: [] });
  value.skills.push({ draft: { name: "cite", description: "Cites.", instructions: "Cite it." }, origin: "a", leftOut: 0 },
    { draft: { name: "lint", description: "Lints.", instructions: "Run lint." }, origin: "a", leftOut: 0, bot: "Orin" });
  value.connectors.push({ name: "docs", origin: "a", needs: ["TOKEN"], spec: { name: "docs", transport: "stdio", command: "docs-mcp", env: { TOKEN: "" } } });
  value.automations.push({ name: "Daily", bot: "Nova", instructions: "Read news." });
  value.channels.push({ name: "Team", lead: "Nova", members: ["Orin"], responder: "lead", instructions: "" });
  return value;
}

function here(variant: Existing["variant"]): Existing {
  return { variant, skills: [{ name: "cite", instructions: "Different." }], connectors: [], bots: [{ id: "b1", name: "Nova", personality: "Old soul." }],
    automations: [], channels: [], instructions: "", person: "" };
}

function fakeTarget(variant: Existing["variant"]) {
  const log: string[] = [];
  let next = 0;
  const target: SetupTarget = {
    existing: async () => here(variant),
    addSkill: async (skill, { replace, botId }) => { log.push(`skill ${skill.draft.name}${botId ? `@${botId}` : ""}${replace ? " replace" : ""}`); return skill.draft.name; },
    addConnector: async (connector) => { log.push(`connector ${connector.name}`); return { id: `c-${connector.name}`, name: connector.name, needsSignIn: connector.needs.length > 0 }; },
    addInstructions: async (_text, origin) => { log.push(`instructions ${origin}`); },
    addPerson: async () => { log.push("person"); },
    ...(variant === "crew" ? { crew: {
      saveBot: async (bot, { replaceId, name }) => { log.push(`bot ${name}${replaceId ? ` replace ${replaceId}` : ""}`); return { id: replaceId ?? `n${++next}`, name }; },
      setConnectors: async (botId, ids) => { log.push(`connectors ${botId} ${ids.join(",")}`); },
      writeMemory: async (botId) => { log.push(`memory ${botId}`); },
      addAutomation: async (automation, botId) => { log.push(`automation ${automation.name} ${botId}`); },
      saveChannel: async (channel, ids) => { log.push(`channel ${channel.name} ${ids.leadId} ${ids.memberIds.join(",")}`); },
    } } : {}),
  };
  return { target, log };
}

describe("planning and applying an import", () => {
  it("marks conflicts and what this variant keeps", () => {
    const crew = planOf(bundle(), here("crew"), "t");
    expect(crew.items.find((item) => item.group === "bots" && item.name === "Nova")).toMatchObject({ state: "conflict", checked: true });
    expect(crew.items.find((item) => item.group === "skills" && item.name === "cite")).toMatchObject({ state: "conflict" });
    // A bot's own skill is not compared with the shared library in Crew.
    expect(crew.items.find((item) => item.group === "skills" && item.name === "lint")).toMatchObject({ state: "new", detail: "Orin" });
    expect(crew.items.find((item) => item.group === "connectors")).toMatchObject({ needsSignIn: true });
    expect(crew.items.find((item) => item.id === "memory:-1")).toMatchObject({ name: "about" });
    const classic = planOf(bundle(), here("classic"), "t");
    expect(classic.items.filter((item) => item.unsupported).map((item) => item.group).sort()).toEqual(["automations", "bots", "bots", "channels", "memory"]);
    expect(classic.items.find((item) => item.id === "instructions:-1")).toMatchObject({ name: "about", checked: true });
  });

  it("applies choices in Crew: keep both renames, replace overwrites, bots get their connectors, skills and memory", async () => {
    const { target, log } = fakeTarget("crew");
    const plan = planOf(bundle(), here("crew"), "t");
    const choices = Object.fromEntries(plan.items.map((item) => [item.id, item.state === "conflict" ? "keepBoth" : "add"] as const));
    const result = await applyBundle(bundle(), { ...choices, "skills:0": "replace" }, target);
    expect(log).toEqual([
      "instructions ~/.claude/CLAUDE.md", "person", "connector docs",
      "bot Nova 2", "connectors n1 c-docs", "bot Orin", "memory n1",
      "skill cite replace", "skill lint@n2",
      "channel Team n1 n2", "automation Daily n1",
    ]);
    expect(result.firstBot).toBe("n1");
    expect(result.needsSignIn).toEqual([{ id: "c-docs", name: "docs" }]);
    expect(result.replaced).toEqual([{ group: "skills", name: "cite" }]);
  });

  it("skips what depends on a bot that is not here, and writes no Crew-only part in classic", async () => {
    const crew = fakeTarget("crew");
    const result = await applyBundle(bundle(), { "bots:1": "skip", "skills:1": "add", "channels:0": "add", "automations:0": "add" }, crew.target);
    // Orin was skipped: its own skill and the channel it is in stay out; Nova is already here, so its automation comes in.
    expect(result.skipped.map((entry) => entry.group).sort()).toEqual(["channels", "skills"]);
    expect(crew.log).toContain("automation Daily b1");
    const classic = fakeTarget("classic");
    await applyBundle(bundle(), Object.fromEntries(planOf(bundle(), here("classic"), "t").items.map((item) => [item.id, "add"])), classic.target);
    expect(classic.log).toEqual(["instructions ~/.claude/CLAUDE.md", "person", "connector docs", "skill cite", "skill lint"]);
  });

  it("finds free names", () => {
    expect(freeName("Nova", (name) => ["Nova", "Nova 2"].includes(name))).toBe("Nova 3");
    expect(freeName("cite", (name) => name === "cite", true)).toBe("cite-2");
  });
});
