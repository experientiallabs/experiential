import { mkdir, mkdtemp, open, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { SetupBundle, ToolId } from "../types.js";
import type { Machine } from "./source.js";
import { directoryMatch, variableNames } from "./tool-connectors.js";
import { importsOf, skillName } from "./tool-read.js";
import { toolSources } from "./tools.js";

let home = "";
afterEach(async () => { if (home) await rm(home, { recursive: true, force: true }); home = ""; });

const SECRETS = ["sk-live-claude-4f9a8b7c6d5e", "ghp_claudeEnvToken123456789012345678901", "codex-header-secret-9911", "ctx7-bearer-2288", "gem-api-key-7731", "oc-remote-token-5521", "desktop-secret-6612"];

async function write(path: string, text: string) {
  await mkdir(dirname(join(home, path)), { recursive: true });
  await writeFile(join(home, path), text);
}
const machine = (env: Record<string, string> = {}): Machine => ({ home, platform: "linux", env });
const reader = (tool: ToolId) => toolSources().find((source) => source.id === `tool:${tool}`)!;
const read = (tool: ToolId, env?: Record<string, string>) => reader(tool).read(machine(env));
const noSecrets = (bundle: SetupBundle | null) => {
  const json = JSON.stringify(bundle);
  for (const secret of SECRETS) expect(json).not.toContain(secret);
  expect(json).not.toMatch(/Bearer/);
};

async function claudeHome() {
  await write(".claude/CLAUDE.md", "# Me\n\nPrefer small diffs. See @~/notes/style.md and @docs/extra.md.\n\n```\n@not/an/import.md\n```\nInline `@also/not.md` stays.\n");
  await write("notes/style.md", "Use tabs. Also @nested.md\n");
  await write("notes/nested.md", "Nested rule.\n");
  await write(".claude/rules/testing.md", "Always run the tests.\n");
  await write(".claude/rules/frontend.md", "---\npaths:\n  - \"src/**/*.tsx\"\n---\nUse hooks.\n");
  await write(".claude/agents/review/code-reviewer.md", [
    "---", "name: code-reviewer", "description: Reviews diffs for bugs.\n  Use after edits.", "tools: Read, Grep, Glob, Bash", "disallowedTools: Write",
    "model: sonnet", "permissionMode: default", "maxTurns: 20", "skills:\n  - tidy", "memory: user", "color: purple", "effort: high", "---",
    "You are a careful reviewer. Look for bugs first.", "",
  ].join("\n"));
  await write(".claude/agents/zz-dup.md", "---\nname: code-reviewer\ndescription: Second copy.\n---\nIgnored.\n");
  await write(".claude/skills/tidy/SKILL.md", "---\nname: tidy\ndescription: Tidies code.\n---\n\nRun !`git status` and tidy.\n");
  await write(".claude/skills/tidy/helper.py", "print(1)\n");
  await write(".claude/skills/tidy/ref.md", "x\n");
  await write(".claude/skills/.trash/old/SKILL.md", "---\nname: old\ndescription: Gone.\n---\nOld.\n");
  await write(".claude/commands/deploy.md", "---\ndescription: Deploy the app\nargument-hint: [env]\n---\nDeploy to $ARGUMENTS.\n");
  await write(".claude.json", JSON.stringify({
    numStartups: 42, userID: "abc",
    projects: { "/Users/me/app": { mcpServers: { "project-only": { command: "npx", args: ["project-mcp"] } }, history: [{ display: "secret prompt" }] } },
    mcpServers: {
      sentry: { type: "http", url: "https://sentry.example.com/mcp", headers: { Authorization: `Bearer ${SECRETS[0]}` } },
      github: { command: "npx", args: ["-y", "@modelcontextprotocol/server-github"], env: { GITHUB_TOKEN: SECRETS[1], API_BASE: "${API_BASE_URL}" } },
      linear: { type: "http", url: "https://mcp.linear.app/mcp" },
      helper: { type: "http", url: "https://helper.example.com/mcp", headersHelper: "/usr/local/bin/get-headers" },
    },
  }, null, 2));
}

describe("Claude Code", () => {
  it("reads instructions with imports, agents, skills, commands and user-scope servers only", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await claudeHome();
    const bundle = await read("claudeCode");
    expect(bundle?.source).toEqual({ kind: "tool", tool: "claudeCode" });
    const main = bundle!.instructions.find((entry) => entry.origin === "~/.claude/CLAUDE.md")!;
    expect(main.text).toContain("Prefer small diffs.");
    expect(main.text).toContain("Use tabs.");
    expect(main.text).toContain("Nested rule.");
    expect(bundle!.instructions.map((entry) => entry.origin)).toEqual(["~/.claude/CLAUDE.md", "~/.claude/rules/testing.md"]);
    expect(bundle!.notes).toContainEqual({ key: "setup.note.unresolvedImports", params: { count: 1, files: "docs/extra.md" } });
    expect(bundle!.bots).toEqual([{ name: "code-reviewer", role: "Reviews diffs for bugs. Use after edits.", personality: "You are a careful reviewer. Look for bugs first.", sourceModel: "sonnet", color: "violet", connectors: [] }]);
    expect(bundle!.skills.map((skill) => [skill.draft.name, skill.draft.manualOnly ?? false, skill.leftOut])).toEqual([["tidy", false, 2], ["deploy", true, 0]]);
    expect(bundle!.notes).toContainEqual({ key: "setup.note.shellBlocks", params: { count: 1 } });
    const names = bundle!.connectors.map((connector) => connector.name);
    expect(names).toEqual(["mcp-sentry", "mcp-github", "linear", "helper"]);
    expect(names).not.toContain("project-only");
    expect(bundle!.connectors.find((connector) => connector.name === "linear")).toEqual({ catalogId: "linear", name: "linear", origin: "~/.claude.json", needs: [] });
    const github = bundle!.connectors.find((connector) => connector.name === "mcp-github")!;
    expect(github.spec?.env).toEqual({ GITHUB_TOKEN: "", API_BASE: "" });
    expect(github.needs).toEqual(expect.arrayContaining(["GITHUB_TOKEN", "API_BASE", "API_BASE_URL"]));
    expect(bundle!.connectors.find((connector) => connector.name === "mcp-sentry")!.spec?.headers).toEqual({ Authorization: "" });
    expect(JSON.stringify(bundle)).not.toContain("get-headers");
    expect(bundle!.secretsLeftOut).toBeGreaterThanOrEqual(2);
    noSecrets(bundle);
    expect((await reader("claudeCode").detect(machine()))?.counts).toMatchObject({ bots: 1, skills: 2, connectors: 4, instructions: 2 });
  });

  it("honours CLAUDE_CONFIG_DIR, skips an oversized state file and CLAUDE.md, refuses linked folders", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await write("cfg/CLAUDE.md", "From the config dir.\n");
    await write("cfg/.claude.json", JSON.stringify({ mcpServers: { a: { command: "npx", args: ["a-mcp"] } } }));
    expect((await read("claudeCode", { CLAUDE_CONFIG_DIR: join(home, "cfg") }))?.instructions[0]?.origin).toBe("~/cfg/CLAUDE.md");
    expect((await read("claudeCode", { CLAUDE_CONFIG_DIR: "relative/cfg" }))).toBeNull();

    await write(".claude.json", "{}");
    const big = await open(join(home, ".claude.json"), "r+");
    await big.truncate(256 * 1024 * 1024 + 1);
    await big.close();
    await write(".claude/CLAUDE.md", "x".repeat(1024 * 1024 + 1));
    await write("elsewhere/agents/linked.md", "---\nname: linked\ndescription: Linked.\n---\nHi.\n");
    await write("elsewhere/skills/linked/SKILL.md", "---\nname: linked\ndescription: Linked.\n---\nHi.\n");
    await symlink(join(home, "elsewhere", "agents"), join(home, ".claude", "agents"));
    await symlink(join(home, "elsewhere", "skills"), join(home, ".claude", "skills"));
    expect(await read("claudeCode")).toBeNull();
    expect(await reader("claudeCode").detect(machine())).toBeNull();
  });

  it("caps skills at 200 and survives malformed files", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await Promise.all(Array.from({ length: 500 }, (_, at) => write(`.claude/skills/s${String(at).padStart(3, "0")}/SKILL.md`, `---\nname: s${at}\ndescription: Skill ${at}.\n---\nDo ${at}.\n`)));
    await write(".claude/agents/broken.md", "---\nname: [unclosed\n---\nBody\n");
    await write(".claude/commands/Weird Name!!.md", "Run it.\n");
    await write(".claude/commands/___.md", "Nameless.\n");
    await write(".claude.json", "{ \"mcpServers\": { \"a\": ");
    const bundle = await read("claudeCode");
    expect(bundle!.skills).toHaveLength(200);
    expect(bundle!.bots).toEqual([]);
    expect(bundle!.connectors).toEqual([]);
    expect(bundle!.skills.some((skill) => skill.draft.name === "weird-name")).toBe(false);
  });
});

describe("Codex", () => {
  it("reads the effective AGENTS file, developer instructions, agents, skills, prompts and servers", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await write(".codex/AGENTS.override.md", "  \n");
    await write(".codex/AGENTS.md", "Codex global rules.\n");
    await write(".codex/config.toml", [
      'model = "gpt-6-luna"', 'developer_instructions = """', "Answer briefly.", '"""', "",
      "[[skills.config]]", 'name = "off-skill"', "enabled = false", "",
      "[agents]", "max_threads = 4", "[agents.planner]", 'description = "Plans work."', 'config_file = "roles/planner.toml"', "",
      "[mcp_servers.docs]", 'url = "https://docs.example.com/mcp"', 'bearer_token_env_var = "DOCS_TOKEN"',
      `http_headers = { "X-Team" = "${SECRETS[2]}" }`, 'env_http_headers = { "X-Org" = "DOCS_ORG" }', 'http_headers_helper = "/bin/helper"', "",
      "[mcp_servers.docs.oauth]", 'client_secret = "oauth-client-secret-1"', "",
      "[mcp_servers.fs]", 'command = "npx"', 'args = ["-y", "fs-mcp"]', 'env_vars = ["HOME_DIR"]', "",
      "[mcp_servers.fs.env]", 'FS_KEY = "abc-fs-secret"', "",
      "[mcp_servers.off]", 'command = "off-mcp"', "enabled = false", "",
    ].join("\n"));
    await write(".codex/roles/planner.toml", 'developer_instructions = "Plan in steps."\nmodel = "gpt-6-sol"\n');
    await write(".codex/agents/team/reviewer.toml", 'name = "reviewer"\ndescription = "Reviews PRs."\ndeveloper_instructions = """\nReview carefully.\n"""\nmodel = "gpt-6-luna"\nmodel_reasoning_effort = "high"\n');
    await write(".codex/agents/explorer.toml", 'name = "explorer"\ndescription = "Built in."\ndeveloper_instructions = "x"\n');
    await write(".agents/skills/shared/SKILL.md", "---\nname: shared\ndescription: Shared skill.\n---\nShared.\n");
    await write(".codex/skills/off-skill/SKILL.md", "---\nname: off-skill\ndescription: Off.\n---\nOff.\n");
    await write(".codex/skills/manual/SKILL.md", "---\nname: manual\ndescription: Manual.\n---\nManual.\n");
    await write(".codex/skills/manual/agents/openai.yaml", "policy:\n  allow_implicit_invocation: false\n");
    await write(".codex/skills/.system/sys/SKILL.md", "---\nname: sys\ndescription: System.\n---\nSys.\n");
    await write(".codex/prompts/fix.md", "---\ndescription: Fix an issue\n---\nFix $1.\n");
    const bundle = await read("codex");
    expect(bundle!.instructions).toEqual([{ origin: "~/.codex/AGENTS.md", text: "Codex global rules." }, { origin: "~/.codex/config.toml developer_instructions", text: "Answer briefly." }]);
    expect(bundle!.bots).toEqual([
      { name: "reviewer", role: "Reviews PRs.", personality: "Review carefully.", sourceModel: "gpt-6-luna", connectors: [] },
      { name: "planner", role: "Plans work.", personality: "Plan in steps.", sourceModel: "gpt-6-sol", connectors: [] },
    ]);
    expect(bundle!.skills.map((skill) => [skill.draft.name, skill.draft.manualOnly ?? false])).toEqual([["shared", false], ["manual", true], ["fix", true]]);
    expect(bundle!.connectors.map((connector) => connector.name)).toEqual(["docs", "fs"]);
    const docs = bundle!.connectors[0]!;
    expect(docs.needs).toEqual(expect.arrayContaining(["X-Team", "DOCS_TOKEN", "DOCS_ORG"]));
    expect(bundle!.connectors[1]!.needs).toEqual(expect.arrayContaining(["FS_KEY", "HOME_DIR"]));
    expect(JSON.stringify(bundle)).not.toMatch(/oauth-client-secret|abc-fs-secret|\/bin\/helper/);
    noSecrets(bundle);
    // ~/.agents/skills belongs to Codex alone.
    await write(".cursor/mcp.json", "{}");
    expect((await read("cursor"))).toBeNull();
  });

  it("reads files when config.toml is malformed", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await write(".codex/config.toml", "[mcp_servers.x\ncommand = ");
    await write(".codex/AGENTS.md", "Still here.\n");
    const bundle = await read("codex", { CODEX_HOME: join(home, ".codex") });
    expect(bundle!.instructions.map((entry) => entry.text)).toEqual(["Still here."]);
    expect(bundle!.connectors).toEqual([]);
  });
});

describe("Cursor", () => {
  it("reads agents, skills, commands and mcp.json with ${env:X}, and notes the user rules", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await write(".cursor/agents/verifier.md", "---\ndescription: Verifies work.\nmodel: inherit\nreadonly: true\n---\nCheck everything.\n");
    await write(".cursor/skills/group/deploy-app/SKILL.md", "---\nname: deploy-app\ndescription: Deploys.\ndisable-model-invocation: true\n---\nDeploy.\n");
    await write(".cursor/commands/review.md", "Review this change.\n");
    await write(".cursor/mcp.json", JSON.stringify({ mcpServers: {
      context7: { url: "https://mcp.context7.com/mcp", headers: { CONTEXT7_API_KEY: SECRETS[3] } },
      db: { command: "npx", args: ["db-mcp", "--root", "${workspaceFolder}"], env: { DB_URL: "${env:DATABASE_URL}" }, envFile: "${userHome}/.env.db" },
    } }));
    const bundle = await read("cursor");
    expect(bundle!.bots).toEqual([{ name: "verifier", role: "Verifies work.", personality: "Check everything.", connectors: [] }]);
    expect(bundle!.skills.map((skill) => [skill.draft.name, skill.draft.manualOnly])).toEqual([["deploy-app", true], ["review", true]]);
    expect(bundle!.skills[1]!.draft.description).toBe("Review this change.");
    expect(bundle!.connectors[0]).toEqual({ catalogId: "context7", name: "context7", origin: "~/.cursor/mcp.json", needs: [] });
    expect(bundle!.connectors[1]!.needs).toEqual(expect.arrayContaining(["DB_URL", "DATABASE_URL"]));
    expect(bundle!.connectors[1]!.needs).not.toContain("workspaceFolder");
    expect(bundle!.notes).toContainEqual({ key: "setup.note.cursorUserRules" });
    noSecrets(bundle);
  });
});

describe("OpenCode", () => {
  it("reads V1 config, markdown agents in agent/ and agents/, skills, commands and servers", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await write(".config/opencode/AGENTS.md", "OpenCode rules.\n");
    await write(".config/opencode/agent/docs-writer.md", "---\ndescription: Writes docs.\nmode: subagent\nmodel: anthropic/claude-sonnet-4-5\ntemperature: 0.2\ntools:\n  write: true\n---\nWrite clear docs.\n");
    await write(".config/opencode/agents/team/reviewer.md", "---\ndescription: Reviews.\nmode: all\n---\nReview.\n");
    await write(".config/opencode/agents/off.md", "---\ndescription: Off.\ndisable: true\n---\nOff.\n");
    await write(".config/opencode/skills/git-release/SKILL.md", "---\nname: git-release\ndescription: Releases.\nmetadata:\n  opencode/autoinvoke: false\n---\nRelease.\n");
    await write(".config/opencode/command/test.md", "---\ndescription: Run tests\nagent: build\n---\nRun the tests: !`npm test`\n");
    await write(".config/opencode/opencode.jsonc", `{
      // V1 shape
      "$schema": "https://opencode.ai/config.json",
      "agent": {
        "build": { "model": "anthropic/claude-sonnet-4-5" },
        "security": { "description": "Audits security.", "mode": "subagent", "prompt": "Audit for vulnerabilities.", "model": "openai/gpt-6-luna" },
        "filed": { "description": "From a file.", "prompt": "{file:./prompts/filed.txt}" },
      },
      "command": { "lint": { "template": "Lint the code.", "description": "Lint" } },
      "mcp": {
        "local-fs": { "type": "local", "command": ["npx", "-y", "fs-mcp"], "environment": { "FS_TOKEN": "{env:FS_TOKEN}" }, "enabled": true },
        "remote": { "type": "remote", "url": "https://remote.example.com/mcp", "headers": { "Authorization": "Bearer ${SECRETS[5]}" } },
        "off": { "type": "local", "command": ["off"], "enabled": false },
      },
    }`);
    const bundle = await read("opencode");
    expect(bundle!.instructions).toEqual([{ origin: "~/.config/opencode/AGENTS.md", text: "OpenCode rules." }]);
    expect(bundle!.bots.map((bot) => [bot.name, bot.sourceModel, bot.personality])).toEqual([
      ["docs-writer", "anthropic/claude-sonnet-4-5", "Write clear docs."], ["team/reviewer", undefined, "Review."],
      ["security", "openai/gpt-6-luna", "Audit for vulnerabilities."], ["filed", undefined, ""],
    ]);
    expect(bundle!.skills.map((skill) => [skill.draft.name, skill.draft.manualOnly ?? false])).toEqual([["git-release", true], ["test", true], ["lint", true]]);
    expect(bundle!.connectors.map((connector) => connector.name)).toEqual(["local-fs", "remote"]);
    expect(bundle!.connectors[0]!.spec).toMatchObject({ transport: "stdio", command: "npx", args: ["-y", "fs-mcp"], env: { FS_TOKEN: "" } });
    expect(bundle!.connectors[1]!.needs).toEqual(["Authorization"]);
    noSecrets(bundle);
  });

  it("reads V2 servers and agents, honouring XDG_CONFIG_HOME", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await write("xdg/opencode/opencode.json", JSON.stringify({
      agents: { researcher: { description: "Researches.", mode: "subagent", system: "Find sources.", model: { providerID: "openai", model: "gpt-6-sol" } }, gone: { disabled: true, system: "x" } },
      mcp: { timeout: { startup: 5000 }, servers: { search: { type: "remote", url: "https://search.example.com/mcp", headers: { "X-Key": "{env:SEARCH_KEY}" }, disabled: false } } },
    }));
    const bundle = await read("opencode", { XDG_CONFIG_HOME: join(home, "xdg") });
    expect(bundle!.bots).toEqual([{ name: "researcher", role: "Researches.", personality: "Find sources.", sourceModel: "openai/gpt-6-sol", connectors: [] }]);
    expect(bundle!.connectors.map((connector) => [connector.name, connector.needs])).toEqual([["search", ["X-Key", "SEARCH_KEY"]]]);
  });
});

describe("Gemini CLI and Claude Desktop", () => {
  it("reads GEMINI.md (or context.fileName), agents, skills, commands and enabled servers", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await write(".gemini/AGENTS.md", "Gemini via AGENTS.\n");
    await write(".gemini/GEMINI.md", "Not read: fileName is set.\n");
    await write(".gemini/settings.json", JSON.stringify({
      context: { fileName: ["AGENTS.md", "CONTEXT.md"] },
      skills: { disabled: ["quiet"] },
      mcp: { excluded: ["blocked"] },
      mcpServers: {
        weather: { command: "node", args: ["weather.js"], env: { API_KEY: SECRETS[4], REGION: "$GEMINI_REGION" }, trust: true },
        stream: { httpUrl: "https://stream.example.com/mcp", headers: { Authorization: "Bearer abc" } },
        events: { url: "https://events.example.com/sse" },
        blocked: { command: "blocked" },
        Paused: { command: "paused" },
      },
    }));
    await write(".gemini/mcp-server-enablement.json", JSON.stringify({ paused: { enabled: false } }));
    await write(".gemini/mcp-oauth-tokens.json", JSON.stringify({ token: "never-read-token" }));
    await write(".gemini/agents/triage.md", "---\nname: triage\ndescription: Triages issues.\nkind: local\nmodel: gemini-3-pro\ntools:\n  - read_file\n---\nTriage.\n");
    await write(".gemini/agents/remote.md", "---\nname: remote\ndescription: A2A.\nkind: remote\n---\nRemote.\n");
    await write(".gemini/skills/quiet/SKILL.md", "---\nname: quiet\ndescription: Off.\n---\nQuiet.\n");
    await write(".gemini/skills/loud/SKILL.md", "---\nname: loud\ndescription: On.\n---\nLoud.\n");
    await write(".gemini/commands/git/commit.toml", 'description = "Write a commit message"\nprompt = """\nWrite a commit for {{args}}.\n!{git diff --staged}\n"""\n');
    await write(".gemini/commands/bad.toml", "prompt = ");
    const bundle = await read("gemini");
    expect(bundle!.instructions).toEqual([{ origin: "~/.gemini/AGENTS.md", text: "Gemini via AGENTS." }]);
    expect(bundle!.bots).toEqual([{ name: "triage", role: "Triages issues.", personality: "Triage.", sourceModel: "gemini-3-pro", connectors: [] }]);
    expect(bundle!.skills.map((skill) => [skill.draft.name, skill.draft.manualOnly ?? false])).toEqual([["loud", false], ["git-commit", true]]);
    expect(bundle!.notes).toContainEqual({ key: "setup.note.shellBlocks", params: { count: 1 } });
    expect(bundle!.connectors.map((connector) => [connector.name, connector.spec?.transport])).toEqual([["weather", "stdio"], ["stream", "http"], ["events", "sse"]]);
    expect(bundle!.connectors[0]!.needs).toEqual(expect.arrayContaining(["API_KEY", "REGION", "GEMINI_REGION"]));
    expect(JSON.stringify(bundle)).not.toContain("never-read-token");
    noSecrets(bundle);
  });

  it("reads Claude Desktop servers and answers null when a tool is absent", async () => {
    home = await mkdtemp(join(tmpdir(), "setup-tools-"));
    await write(".config/Claude/claude_desktop_config.json", JSON.stringify({ mcpServers: { files: { command: "npx", args: ["files-mcp", "--token", SECRETS[6]] } } }));
    const bundle = await read("claudeDesktop");
    expect(bundle!.connectors.map((connector) => [connector.name, connector.spec?.args, connector.needs])).toEqual([["files", ["files-mcp", "--token", "${TOKEN}"], ["TOKEN"]]]);
    noSecrets(bundle);
    for (const tool of ["claudeCode", "codex", "cursor", "opencode", "gemini"] as const) {
      expect(await read(tool)).toBeNull();
      expect(await reader(tool).detect(machine())).toBeNull();
    }
  });
});

describe("helpers", () => {
  it("finds imports outside code, names skills, matches the directory and finds variables", () => {
    expect(importsOf("See @a.md, @~/b.md and @./c/d.md.\n`@e.md`\n```\n@f.md\n```\nmail me@x.com @Design\\ Docs/x.md @\"q.md\"")).toEqual(["a.md", "~/b.md", "./c/d.md", "Design Docs/x.md"]);
    expect(skillName("My Skill!")).toBe("my-skill");
    expect(skillName("___")).toBeNull();
    expect(directoryMatch("https://mcp.linear.app/mcp/")).toBe("linear");
    expect(directoryMatch("https://example.com/mcp")).toBeUndefined();
    expect(variableNames('"${A}" "${env:B}" "{env:C}" "$D" "${E:-x}" "${userHome}"').sort()).toEqual(["A", "B", "C", "D", "E"]);
  });
});
