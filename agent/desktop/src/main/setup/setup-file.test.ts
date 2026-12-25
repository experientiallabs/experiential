import { describe, expect, it } from "vitest";
import { parseSetupText, renderSetupFile, SETUP_LIMITS } from "./setup-file.js";
import { emptyBundle } from "./types.js";

const file = (body: Record<string, unknown>) => JSON.stringify({ format: "exp-crew", version: 2, kind: "setup", ...body });

describe("the setup file", () => {
  it("reads an assistant's answer in a code fence, scrubbing secrets and counting them", () => {
    const answer = "Sure! Here it is:\n```json\n" + file({
      person: "I run a bakery. My key is sk-proj-abcdefghijklmnopqrstuvwx1234.",
      instructions: "Answer briefly.",
      bots: [{ name: "Planner", role: "Weekly plans", personality: "Plans the week.", memory: { main: "- Opens at 7", topics: [{ name: "suppliers", text: "Flour from Mill Co." }] },
        skills: [{ name: "order-flour", description: "Orders flour.", instructions: "Call the mill." }] }],
      skills: [{ name: "weekly-report", description: "Writes the report.", instructions: "Sum sales." }],
      connectors: [{ name: "github", catalog: "github" }, { name: "docs", url: "https://mcp.example.com/mcp", needs: ["Authorization"] }],
      automations: [{ name: "Monday plan", bot: "Planner", instructions: "Plan the week.", schedule: { kind: "weekly", time: "08:00", days: [1] } }],
      settings: { appearance: "dark" },
    }) + "\n```\nAnything else?";
    const bundle = parseSetupText(answer, { kind: "ai" }, "ai");
    expect(bundle.person).not.toContain("sk-proj");
    expect(bundle.secretsLeftOut).toBe(1);
    expect(bundle.instructions).toEqual([{ origin: "assistant", text: "Answer briefly." }]);
    expect(bundle.bots[0]).toMatchObject({ name: "Planner", memory: { main: "- Opens at 7", topics: [{ name: "suppliers" }] } });
    expect(bundle.skills.map((skill) => [skill.draft.name, skill.bot])).toEqual([["order-flour", "Planner"], ["weekly-report", undefined]]);
    expect(bundle.connectors).toEqual([
      { name: "github", origin: "file", needs: [], catalogId: "github" },
      { name: "docs", origin: "file", needs: ["Authorization"], spec: { name: "docs", transport: "http", url: "https://mcp.example.com/mcp", headers: { Authorization: "" } } },
    ]);
    expect(bundle.automations[0]!.schedule).toEqual({ kind: "weekly", time: "08:00", days: [1] });
    expect(bundle.settings).toEqual({ appearance: "dark" });
  });

  it("leaves out a connector an assistant may not add, or one the app does not have, and keeps the rest", () => {
    const bundle = parseSetupText(file({ instructions: "Be brief.", connectors: [
      { name: "fs", command: "npx", args: ["fs-mcp"] }, { name: "hubspot", catalog: "hubspot" }, { name: "notion", catalog: "notion" }] }), { kind: "ai" }, "ai");
    expect(bundle.connectors.map((entry) => entry.name)).toEqual(["notion"]);
    expect(bundle.instructions[0]!.text).toBe("Be brief.");
    expect(bundle.notes).toEqual([
      { key: "setup.note.unknownConnectors", params: { count: 1, names: "hubspot" } },
      { key: "setup.note.commandsLeftOut", params: { count: 1, names: "fs" } },
    ]);
  });

  it("refuses what is out of shape", () => {
    expect(() => parseSetupText(file({ bots: [{ name: "A", tools: ["Bash"] }] }), { kind: "ai" }, "ai")).toThrow(/unknown field "tools"/);
    expect(() => parseSetupText(file({ extra: 1 }), { kind: "ai" }, "ai")).toThrow(/unknown field "extra"/);
    expect(() => parseSetupText(file({ connectors: [{ name: "x", url: "http://evil.example.com" }] }), { kind: "ai" }, "ai")).toThrow(/https/);
    expect(() => parseSetupText(file({ connectors: [{ name: "x", url: "https://a.example", needs: ["sk-proj-abc def"] }] }), { kind: "ai" }, "ai")).toThrow(/names of keys/);
    expect(() => parseSetupText(file({ person: "x".repeat(SETUP_LIMITS.person + 1) }), { kind: "ai" }, "ai")).toThrow(/longer than/);
    expect(() => parseSetupText(file({ bots: Array.from({ length: SETUP_LIMITS.bots + 1 }, (_, n) => ({ name: `B${n}` })) }), { kind: "ai" }, "ai")).toThrow(/more than/);
    expect(() => parseSetupText(JSON.stringify({ format: "exp-crew", version: 3, kind: "setup" }), { kind: "ai" }, "ai")).toThrow(/newer version/);
    expect(() => parseSetupText("not json at all {", { kind: "ai" }, "ai")).toThrow(/setup file/);
    expect(() => parseSetupText("x".repeat(9 * 1024 * 1024), { kind: "ai" }, "ai")).toThrow(/8 MB/);
    expect(() => parseSetupText(file({ automations: [{ name: "A", bot: "B", instructions: "x", schedule: { kind: "daily", time: "25:00" } }] }), { kind: "ai" }, "ai")).toThrow(/09:30/);
  });

  it("allows a command server from a file, with no values", () => {
    const bundle = parseSetupText(file({ connectors: [{ name: "fs", command: "npx", args: ["-y", "fs-mcp"], needs: ["ROOT_TOKEN"] }] }), { kind: "file", name: "x" }, "file");
    expect(bundle.connectors[0]!.spec).toEqual({ name: "fs", transport: "stdio", command: "npx", args: ["-y", "fs-mcp"], env: { ROOT_TOKEN: "" } });
  });

  it("still reads a version 1 Crew file", () => {
    const v1 = "---\nformat: exp-crew\nversion: 1\nkind: bot\nname: Nova\nbots:\n  - name: Nova\n    role: Research\n    color: blue\n    skills:\n      - name: cite\n        description: Cites.\n        instructions: Always cite.\n---\n";
    const bundle = parseSetupText(v1, { kind: "file", name: "nova.crew.md" }, "file");
    expect(bundle.bots).toEqual([{ name: "Nova", role: "Research", personality: "", color: "blue", connectors: [] }]);
    expect(bundle.skills[0]).toMatchObject({ draft: { name: "cite" }, bot: "Nova" });
  });

  it("round trips through its own file, with no secret in it", () => {
    const bundle = emptyBundle({ kind: "file", name: "" });
    bundle.person = "Baker.";
    bundle.instructions.push({ origin: "", text: "Be brief." });
    bundle.bots.push({ name: "Planner", role: "Plans", personality: "Plans weeks.", color: "teal", model: "experiential-large", connectors: ["docs"], memory: { main: "- fact", topics: [{ name: "notes", text: "long notes" }] } });
    bundle.skills.push({ draft: { name: "cite", description: "Cites.", instructions: "Cite.", manualOnly: true }, origin: "", leftOut: 0, bot: "Planner" });
    bundle.connectors.push({ name: "docs", origin: "", needs: ["Authorization"], spec: { name: "docs", transport: "http", url: "https://mcp.example.com/mcp", headers: { Authorization: "Bearer secret-value" } } });
    bundle.automations.push({ name: "Daily", bot: "Planner", instructions: "Do it.", schedule: { kind: "daily", time: "09:00" }, timeZone: "Europe/Paris" });
    bundle.settings = { appearance: "light" };
    const text = renderSetupFile(bundle, "My setup");
    expect(text).not.toContain("Bearer");
    const back = parseSetupText(text, { kind: "file", name: "a" }, "file");
    expect(back.person).toBe("Baker.");
    expect(back.bots[0]).toEqual(bundle.bots[0]);
    expect(back.skills[0]!.draft).toEqual(bundle.skills[0]!.draft);
    expect(back.connectors[0]!.spec!.headers).toEqual({ Authorization: "" });
    expect(back.automations).toEqual(bundle.automations);
  });
});

describe("the setup file's JSON Schema", () => {
  it("names exactly the keys the reader accepts", async () => {
    const { readFile } = await import("node:fs/promises");
    const schema = JSON.parse(await readFile(new URL("./setup-file.schema.json", import.meta.url), "utf8"));
    expect(Object.keys(schema.properties).sort()).toEqual(["automations", "bots", "channels", "connectors", "format", "instructions", "kind", "name", "person", "settings", "skills", "version"]);
    expect(Object.keys(schema.$defs.bot.properties).sort()).toEqual(["color", "connectors", "memory", "model", "name", "personality", "role", "skills"]);
    expect(Object.keys(schema.$defs.connector.properties).sort()).toEqual(["args", "catalog", "command", "name", "needs", "transport", "url"]);
    expect(schema.properties.person.maxLength).toBe(SETUP_LIMITS.person);
    expect(schema.properties.instructions.maxLength).toBe(SETUP_LIMITS.instructions);
    expect(schema.properties.bots.maxItems).toBe(SETUP_LIMITS.bots);
  });
});
