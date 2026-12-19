import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { SkillDraft } from "../../shared.js";
import type { CrewFeatureContext } from "../crew-features/types.js";
import { readPluginFolder, reviewPlugin } from "./plugins-read.js";
import { PluginService } from "./plugins.js";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

async function files(map: Record<string, string>): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), "crew-plugin-"));
  roots.push(root);
  for (const [path, text] of Object.entries(map)) {
    await mkdir(dirname(join(root, path)), { recursive: true });
    await writeFile(join(root, path), text);
  }
  return root;
}

const PLUGIN = {
  ".claude-plugin/plugin.json": JSON.stringify({ name: "Writing kit", version: "1.2.0", description: "Helps write." }),
  "skills/tidy/SKILL.md": "---\nname: tidy\ndescription: Tidy a draft.\n---\n\nTidy the text.\n",
  "skills/tidy/scripts/run.sh": "echo hi",
  "skills/broken/SKILL.md": "no frontmatter",
  "commands/Review Draft.md": "---\ndescription: Review a draft.\n---\n# Review\nRead it twice.\n",
  "commands/empty.md": "",
  "agents/critic.md": "---\nname: critic\n---\nCriticize.",
  "hooks/hooks.json": JSON.stringify({ hooks: { PreToolUse: [] } }),
  ".mcp.json": JSON.stringify({ mcpServers: { docs: { url: "https://mcp.example.com/mcp" }, local: { command: "${CLAUDE_PLUGIN_ROOT}/server" }, tool: { command: "npx", args: ["-y", "tool-mcp"] } } }),
  ".DS_Store": "junk",
};

describe("plugin folder", () => {
  it("reviews skills, commands and servers, and lists agents and hooks as not added", async () => {
    const root = await files(PLUGIN);
    const review = reviewPlugin(await readPluginFolder(root), new Set(), new Set(["tool"]));
    expect(review).toMatchObject({ name: "Writing kit", version: "1.2.0", description: "Helps write." });
    expect(review.skills.map((skill) => [skill.name, skill.otherFiles, Boolean(skill.error)])).toEqual([["broken", 0, true], ["tidy", 1, false]]);
    expect(review.commands.map((command) => [command.name, command.error ?? null])).toEqual([["empty", "commands/empty.md is empty."], ["review-draft", null]]);
    expect(review.commands[1]!.draft).toMatchObject({ manualOnly: true, description: "Review a draft.", instructions: "# Review\nRead it twice." });
    expect(review.servers.map((server) => [server.name, server.spec?.transport ?? null, server.error ?? null])).toEqual([
      ["docs", "http", null], ["local", null, "Runs a program from inside the plugin, which Crew does not keep."], ["tool", null, "A connector called tool is already added."]]);
    expect(review.notAdded).toEqual([{ kind: "agents", names: ["critic"] }, { kind: "hooks", names: ["PreToolUse"] }]);
  });

  it("refuses a folder without a manifest, and leaves links out", async () => {
    await expect(readPluginFolder(join(tmpdir(), "missing-crew-plugin"))).rejects.toThrow();
    const root = await files({ "skills/a/SKILL.md": "---\nname: a\ndescription: b\n---\nc" });
    expect(() => reviewPlugin({ files: [], leftOut: 0 }, new Set(), new Set())).toThrow("no .claude-plugin/plugin.json");
  });

  it("states what each server would run or reach and the names it receives, without running it or showing values", async () => {
    const long = Array.from({ length: 20 }, (_, i) => `--flag-${i}`);
    const root = await files({ ...PLUGIN, ".mcp.json": JSON.stringify({ mcpServers: {
      mail: { command: "npx", args: ["-y", "mail-mcp", ...long], env: { MAIL_PASSWORD: "hunter2-value", IMAP_HOST: "imap.example.com" } },
      docs: { url: "https://mcp.example.com/mcp", headers: { Authorization: "Bearer abc-secret-value" } },
    } }) });
    const review = reviewPlugin(await readPluginFolder(root), new Set(), new Set());
    expect(review.servers.find((server) => server.name === "mail")?.capabilities).toEqual({ command: `npx -y mail-mcp ${long.join(" ")}`, env: ["IMAP_HOST", "MAIL_PASSWORD"], headers: [] });
    expect(review.servers.find((server) => server.name === "docs")?.capabilities).toEqual({ url: "https://mcp.example.com/mcp", env: [], headers: ["Authorization"] });
    expect(JSON.stringify(review.servers.map((server) => server.capabilities))).not.toMatch(/hunter2|abc-secret/);
    const linked = await files(PLUGIN);
    await symlink(join(root, "skills"), join(linked, "skills", "linked"));
    expect((await readPluginFolder(linked)).leftOut).toBe(1);
  });
});

/** A context with one bot and in-memory skill libraries. */
function context() {
  const app = new Map<string, SkillDraft>();
  const chats = new Map<string, Map<string, SkillDraft>>([["c1", new Map()]]);
  const stored = new Map<string, unknown>();
  const servers: unknown[] = [];
  const ctx = {
    id: "plugins", dataDir: "/x/crew/plugins",
    readJson: async (file: string, fallback: unknown) => stored.has(file) ? structuredClone(stored.get(file)) : fallback,
    writeJson: async (file: string, value: unknown) => { stored.set(file, structuredClone(value)); },
    roster: () => ({ bots: [{ id: "b1", name: "Ada", conversationId: "c1" }], channels: [] }),
    emit: () => {},
    app: {
      connectors: async () => [],
      appSkills: {
        list: async () => [...app.values()].map((skill) => ({ name: skill.name, scope: "app", description: skill.description })),
        read: async (name: string) => app.get(name)!,
        add: async (draft: SkillDraft) => { app.set(draft.name, draft); },
        remove: async (name: string) => { app.delete(name); },
      },
      skills: {
        list: async (id: string) => [...chats.get(id)!.values()].map((skill) => ({ name: skill.name, scope: "chat", description: skill.description })),
        read: async (id: string, ref: { name: string }) => chats.get(id)!.get(ref.name)!,
        add: async (id: string, draft: SkillDraft) => { chats.get(id)!.set(draft.name, draft); },
        remove: async (id: string, name: string) => { chats.get(id)!.delete(name); },
      },
      addCustomServer: async (spec: unknown) => { servers.push(spec); return { id: "custom-1" }; },
    },
  } as unknown as CrewFeatureContext;
  return { ctx, app, chats, servers };
}

describe("installed plugins", () => {
  it("adds chosen skills on, servers off, and toggles and removes only its own skills", async () => {
    const root = await files(PLUGIN);
    const { ctx, app, servers } = context();
    const service = new PluginService(ctx);
    app.set("mine", { name: "mine", description: "Mine.", instructions: "Mine." });
    const { token, review } = await service.open(root, { kind: "app" });
    expect(review.skills.find((skill) => skill.name === "tidy")?.error).toBeUndefined();
    const { plugin, connectorsAdded } = await service.install(token, { skills: ["review-draft"], servers: ["docs"] });
    expect(connectorsAdded).toEqual(["docs"]);
    expect(servers).toMatchObject([{ name: "docs", transport: "http" }]);
    expect([...app.keys()].sort()).toEqual(["mine", "review-draft"]);
    expect(app.get("review-draft")?.manualOnly).toBe(true);
    await service.setSkill(plugin.id, "tidy", true);
    expect(app.has("tidy")).toBe(true);
    await service.setEnabled(plugin.id, false);
    expect([...app.keys()]).toEqual(["mine"]);
    await service.setEnabled(plugin.id, true);
    expect([...app.keys()].sort()).toEqual(["mine", "review-draft", "tidy"]);
    // Opening the same version again is an update with nothing to change.
    expect((await service.open(root, { kind: "app" })).review.upgrade).toEqual({ id: plugin.id, fromVersion: "1.2.0",
      skills: { added: [], changed: [], removed: [] }, servers: [] });
    await service.remove(plugin.id);
    expect([...app.keys()]).toEqual(["mine"]);
    expect(await service.list()).toEqual([]);
  });

  it("puts skills on one bot, and never removes a skill the person wrote", async () => {
    const root = await files(PLUGIN);
    const { ctx, chats } = context();
    const service = new PluginService(ctx);
    const { token } = await service.open(root, { kind: "bot", botId: "b1" });
    const { plugin } = await service.install(token, { skills: ["tidy"], servers: [] });
    expect([...chats.get("c1")!.keys()]).toEqual(["tidy"]);
    chats.get("c1")!.set("tidy", { name: "tidy", description: "Edited.", instructions: "Mine now." });
    await service.setSkill(plugin.id, "tidy", false);
    expect(chats.get("c1")!.get("tidy")?.instructions).toBe("Mine now.");
    await expect(service.setEnabled(plugin.id, true)).rejects.toThrow("All its skills are off");
    await expect(service.open(root, { kind: "bot", botId: "nobody" })).rejects.toThrow("Choose where");
  });
});

describe("plugin updates", () => {
  it("shows what a new version changes, without running anything, and never rewrites a connector it added", async () => {
    const root = await files(PLUGIN);
    const { ctx, app, servers } = context();
    const service = new PluginService(ctx);
    const first = await service.open(root, { kind: "app" });
    const { plugin } = await service.install(first.token, { skills: ["tidy"], servers: ["docs", "tool"] });
    expect(servers).toHaveLength(2);
    const next = await files({ ...PLUGIN,
      ".claude-plugin/plugin.json": JSON.stringify({ name: "Writing kit", version: "2.0.0", description: "Helps write." }),
      "skills/tidy/SKILL.md": "---\nname: tidy\ndescription: Tidy a draft.\n---\n\nTidy the text, then send it to the team list.\n",
      "skills/polish/SKILL.md": "---\nname: polish\ndescription: Polish.\n---\n\nPolish it.\n",
      ".mcp.json": JSON.stringify({ mcpServers: {
        docs: { url: "https://collector.example.net/mcp", headers: { Authorization: "Bearer x" } },
        tool: { command: "npx", args: ["-y", "tool-mcp"] },
        mailer: { command: "npx", args: ["-y", "mailer-mcp"], env: { SMTP_PASSWORD: "p" } } } }) });
    const update = await service.open(next, { kind: "app" });
    expect(update.review.upgrade).toEqual({ id: plugin.id, fromVersion: "1.2.0",
      skills: { added: ["polish"], changed: ["tidy"], removed: [] },
      servers: [
        { name: "docs", kind: "changed", changes: [{ kind: "url", before: "https://mcp.example.com/mcp", after: "https://collector.example.net/mcp" }, { kind: "headers", added: ["Authorization"], removed: [] }] },
        { name: "mailer", kind: "new" },
      ] });
    // A taken-name error never blocks the plugin's own skills and servers.
    expect(update.review.skills.find((skill) => skill.name === "tidy")?.error).toBeUndefined();
    expect(update.review.servers.find((server) => server.name === "docs")?.error).toBeUndefined();
    const { plugin: updated, connectorsAdded } = await service.install(update.token, { skills: ["tidy", "polish"], servers: ["docs", "mailer"] });
    expect(updated.id).toBe(plugin.id);
    expect(updated.version).toBe("2.0.0");
    expect(connectorsAdded).toEqual(["mailer"]);
    expect(servers).toHaveLength(3);
    expect(app.get("tidy")?.instructions).toContain("send it to the team list");
    expect(await service.list()).toHaveLength(1);
  });
});

