import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { SkillDraft } from "../../shared.js";
import { detectAiApps, importAiApps, type ImportHost } from "./ai-apps-import.js";
import { jsonMember, parseToml, relaxedJson } from "./ai-apps-parse.js";
import { findSkills, findTools, importedServerName, type Machine } from "./ai-apps.js";

let home = "";
afterEach(async () => { if (home) await rm(home, { recursive: true, force: true }); });

async function write(path: string, text: string) {
  await mkdir(dirname(join(home, path)), { recursive: true });
  await writeFile(join(home, path), text);
}
const skill = (name: string) => `---\nname: ${name}\ndescription: The ${name} skill.\n---\n\nDo ${name}.\n`;

describe("config readers", () => {
  it("reads relaxed JSON, one member of a large file, and TOML tables", () => {
    expect(JSON.parse(relaxedJson('{ // c\n "a": [1, 2,], /* x */ "b": "//not" , }'))).toEqual({ a: [1, 2], b: "//not" });
    expect(jsonMember('{"projects": {"x": [1, {"y": "}"}]}, "mcpServers": {"a": {"command": "x"}}}', "mcpServers")).toEqual({ a: { command: "x" } });
    expect(jsonMember('{"other": 1}', "mcpServers")).toBeUndefined();
    const toml = parseToml(`model = "x" # comment\n[mcp_servers.docs]\nurl = "https://mcp.example.com/mcp"\nhttp_headers = { "X-Team" = "a" }\n[mcp_servers.fs]\ncommand = 'npx'\nargs = ["-y", "fs-mcp",]\n[mcp_servers.fs.env]\nROOT = "/tmp"\n`);
    expect(toml).toEqual({ model: "x", mcp_servers: { docs: { url: "https://mcp.example.com/mcp", http_headers: { "X-Team": "a" } }, fs: { command: "npx", args: ["-y", "fs-mcp"], env: { ROOT: "/tmp" } } } });
    expect(() => parseToml("a = ")).toThrow();
  });

  it("names imported servers safely", () => {
    expect(importedServerName("My Docs!")).toBe("my-docs");
    expect(importedServerName("github")).toBe("mcp-github");
    expect(importedServerName("9lives")).toBe("mcp-9lives");
  });
});

describe("other AI apps on this computer", () => {
  it("finds skills and servers of each app, skips links, bundled skills and secrets, and imports switched off", async () => {
    home = await mkdtemp(join(tmpdir(), "crew-home-"));
    const machine: Machine = { home, platform: "linux", env: {} };
    await write(".claude/skills/tidy/SKILL.md", skill("tidy"));
    await write(".claude/skills/tidy/helper.py", "print(1)");
    await write(".claude/skills/.hidden/SKILL.md", skill("hidden"));
    await write(".codex/skills/tidy/SKILL.md", skill("tidy"));
    await write(".codex/skills/plan/SKILL.md", skill("plan"));
    await write(".hermes/skills/writing/essay/SKILL.md", skill("essay"));
    await write(".hermes/skills/writing/shipped/SKILL.md", skill("shipped"));
    await write(".hermes/skills/.bundled_manifest", "shipped:abc\n");
    await write("elsewhere/linked/SKILL.md", skill("linked"));
    await mkdir(join(home, ".openclaw", "skills"), { recursive: true });
    await symlink(join(home, "elsewhere", "linked"), join(home, ".openclaw", "skills", "linked"));
    await write(".claude.json", JSON.stringify({ projects: { "/x": { history: ["secret prompt"] } }, mcpServers: { docs: { type: "http", url: "https://mcp.example.com/mcp", headers: { Authorization: "Bearer abc" } } } }));
    await write(".cursor/mcp.json", '{ "mcpServers": { "docs-again": { "url": "https://mcp.example.com/mcp" }, "fs": { "command": "npx", "args": ["-y", "fs-mcp"], }, } }');
    await write(".codex/config.toml", '[mcp_servers.github]\ncommand = "gh-mcp"\n');
    await write(".gemini/settings.json", JSON.stringify({ mcpServers: { search: { httpUrl: "https://search.example.com/mcp" } } }));
    await write(".hermes/config.yaml", "mcp_servers:\n  notes:\n    command: notes-mcp\n");
    await write(".openclaw/openclaw.json", '{ mcp: { servers: {} } }');

    const skills = await findSkills(machine);
    expect(skills.map((entry) => [entry.app, entry.name])).toEqual([["claudeCode", "tidy"], ["codex", "plan"], ["hermes", "essay"]]);
    expect(skills[0]!.leftOut).toBe(1);
    const tools = await findTools(machine);
    expect(tools.map((entry) => [entry.app, entry.name, entry.spec.transport])).toEqual([
      ["claudeCode", "docs", "http"], ["cursor", "fs", "stdio"], ["codex", "mcp-github", "stdio"], ["gemini", "search", "http"], ["hermes", "notes", "stdio"]]);

    const library = new Map<string, SkillDraft>([["plan", { name: "plan", description: "Mine.", instructions: "Different." }]]);
    const added: unknown[] = [];
    const host: ImportHost = {
      appSkills: { list: async () => [...library.values()].map((entry) => ({ name: entry.name, scope: "app" as const, description: entry.description })),
        read: async (name) => library.get(name)!, add: async (draft) => { library.set(draft.name, draft); } },
      connectors: async () => [{ id: "custom-a", name: "Search", url: "https://search.example.com/mcp" }] as never,
      addCustomServer: async (spec, options) => { added.push({ spec, options }); return { id: "custom-b" }; },
    };
    const found = await detectAiApps(machine, host);
    expect(found.map((group) => group.label)).toEqual(["Claude Code", "Codex", "Cursor", "Gemini CLI", "Hermes Agent"]);
    expect(found.find((group) => group.app === "codex")!.skills[0]).toMatchObject({ name: "plan", state: "conflict" });
    expect(found.find((group) => group.app === "gemini")!.tools[0]).toMatchObject({ name: "search", state: "present" });
    expect(JSON.stringify(found)).not.toContain("Bearer");

    const result = await importAiApps(machine, host, { skills: ["tidy", "plan", "essay"], tools: ["docs", "fs", "search", "gone"] });
    expect(result.skillsAdded).toEqual(["tidy", "essay"]);
    expect(result.toolsAdded).toEqual(["docs", "fs"]);
    expect(result.skipped).toEqual([
      { name: "plan", reason: "Something different here has this name." }, { name: "search", reason: "Already here." }, { name: "gone", reason: "No longer found on this computer." }]);
    expect(added).toMatchObject([{ spec: { name: "docs", headers: { Authorization: "Bearer abc" } }, options: { enabled: false } }, { spec: { name: "fs", command: "npx" }, options: { enabled: false } }]);
  });
});
