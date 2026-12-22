import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { readProjectFolder } from "./folder.js";
import type { Machine } from "./source.js";

let root = "";
afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); root = ""; });

async function write(path: string, text: string) {
  await mkdir(dirname(join(root, path)), { recursive: true });
  await writeFile(join(root, path), text);
}
const machine = (): Machine => ({ home: join(root, "home"), platform: "linux", env: {} });

describe("a project folder", () => {
  it("reads instruction files, Cursor rules, agents, skills and servers", async () => {
    root = await mkdtemp(join(tmpdir(), "setup-folder-"));
    await mkdir(join(root, "home"), { recursive: true });
    await write("acme/CLAUDE.md", "Project rules. @docs/arch.md\n");
    await write("acme/docs/arch.md", "Architecture notes.\n");
    await write("acme/CLAUDE.local.md", "My local notes.\n");
    await write("acme/AGENTS.md", "Agents rules.\n");
    await write("acme/GEMINI.md", "Gemini rules.\n");
    await write("acme/.cursor/rules/always.mdc", "---\ndescription: Style\nglobs:\nalwaysApply: true\n---\nUse strict mode.\n");
    await write("acme/.cursor/rules/nested/react.mdc", "---\ndescription: React rules\nglobs: src/**/*.tsx\nalwaysApply: false\n---\nPrefer hooks.\n");
    await write("acme/.cursor/rules/plain.md", "Ignored: not .mdc.\n");
    await write("acme/.claude/agents/tester.md", "---\nname: tester\ndescription: Writes tests.\nmodel: haiku\ncolor: green\n---\nWrite tests.\n");
    await write("acme/.codex/agents/ops.toml", 'name = "ops"\ndescription = "Runs ops."\ndeveloper_instructions = "Be careful."\n');
    await write("acme/.cursor/agents/fixer.md", "---\ndescription: Fixes.\n---\nFix.\n");
    await write("acme/.opencode/agents/writer.md", "---\ndescription: Writes.\nmode: subagent\n---\nWrite.\n");
    await write("acme/.claude/skills/release/SKILL.md", "---\nname: release\ndescription: Releases.\n---\nRelease.\n");
    await write("acme/.agents/skills/shared/SKILL.md", "---\nname: shared\ndescription: Shared.\n---\nShared.\n");
    await write("acme/node_modules/pkg/.claude/skills/hidden/SKILL.md", "---\nname: hidden\ndescription: Hidden.\n---\nHidden.\n");
    await write("acme/.mcp.json", JSON.stringify({ mcpServers: { api: { type: "http", url: "https://api.example.com/mcp", headers: { Authorization: "Bearer proj-secret-4411" } } } }));
    await write("acme/.cursor/mcp.json", "{ broken");
    const bundle = await readProjectFolder(machine(), join(root, "acme"));
    expect(bundle.source).toEqual({ kind: "file", name: "acme" });
    expect(bundle.instructions.map((entry) => entry.origin)).toEqual(["acme/CLAUDE.md", "acme/CLAUDE.local.md", "acme/AGENTS.md", "acme/GEMINI.md", "acme/.cursor/rules/always.mdc"]);
    expect(bundle.instructions[0]!.text).toContain("Architecture notes.");
    expect(bundle.bots.map((bot) => [bot.name, bot.color])).toEqual([["tester", "green"], ["fixer", undefined], ["writer", undefined], ["ops", undefined]]);
    expect(bundle.skills.map((skill) => [skill.draft.name, skill.draft.manualOnly ?? false])).toEqual([["react", true], ["release", false], ["shared", false]]);
    expect(bundle.connectors.map((connector) => [connector.name, connector.needs])).toEqual([["api", ["Authorization"]]]);
    expect(JSON.stringify(bundle)).not.toMatch(/proj-secret|Bearer|Hidden/);
  });

  it("refuses links below the folder and is empty for a missing folder", async () => {
    root = await mkdtemp(join(tmpdir(), "setup-folder-"));
    await write("outside/agents/spy.md", "---\nname: spy\ndescription: Outside.\n---\nSpy.\n");
    await write("outside/secret.md", "Outside text.\n");
    await write("proj/CLAUDE.local.md", "See @../outside/secret.md\n");
    await mkdir(join(root, "proj", ".claude"), { recursive: true });
    await symlink(join(root, "outside", "agents"), join(root, "proj", ".claude", "agents"));
    await symlink(join(root, "outside", "secret.md"), join(root, "proj", "CLAUDE.md"));
    const bundle = await readProjectFolder(machine(), join(root, "proj"));
    expect(bundle.bots).toEqual([]);
    expect(bundle.instructions.map((entry) => entry.origin)).toEqual(["proj/CLAUDE.local.md"]);
    expect(JSON.stringify(bundle)).not.toContain("Outside text.");
    expect(bundle.notes).toContainEqual({ key: "setup.note.unresolvedImports", params: { count: 1, files: "../outside/secret.md" } });
    const missing = await readProjectFolder(machine(), join(root, "nope"));
    expect(missing).toMatchObject({ source: { kind: "file", name: "nope" }, instructions: [], bots: [], skills: [], connectors: [] });
  });
});
