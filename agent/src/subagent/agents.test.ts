import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { describeAgents, discoverAgents, loadAgentsFromDir, parseToolList, PROJECT_AGENTS_DIR } from "./agents.js";

let root: string;

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "exp-code-agents-"));
});

afterEach(() => {
  rmSync(root, { recursive: true, force: true });
});

function agentFile(dir: string, file: string, frontmatter: string, body = "Do the thing."): void {
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, file), `---\n${frontmatter}\n---\n${body}\n`);
}

describe("agent definitions", () => {
  it("reads name, description, model, tools and instructions", () => {
    const dir = join(root, "agents");
    agentFile(dir, "reviewer.md", "name: reviewer\ndescription: Reviews code\nmodel: neon\ntools: read, bash", "Review carefully.");
    agentFile(dir, "scout.md", "name: scout\ndescription: Finds files\ntools: [read, grep]");
    agentFile(dir, "broken.md", "name: [unclosed");
    agentFile(dir, "nameless.md", "description: no name");
    writeFileSync(join(dir, "notes.txt"), "ignored");
    const agents = loadAgentsFromDir(dir, "user");
    expect(agents.map((agent) => agent.name)).toEqual(["reviewer", "scout"]);
    expect(agents[0]).toMatchObject({ description: "Reviews code", model: "neon", tools: ["read", "bash"], systemPrompt: "Review carefully.", source: "user" });
    expect(agents[1]).toMatchObject({ model: undefined, tools: ["read", "grep"] });
    expect(describeAgents(agents)).toBe("reviewer (user, model neon): Reviews code; scout (user): Finds files");
    expect(describeAgents([])).toBe("none");
  });

  it("parses either tool list spelling and ignores anything else", () => {
    expect(parseToolList("read, bash ,")).toEqual(["read", "bash"]);
    expect(parseToolList(["read", 3, " edit "])).toEqual(["read", "edit"]);
    // A present field always narrows: an empty or unreadable list means no tools, not all of them.
    expect(parseToolList([])).toEqual([]);
    expect(parseToolList("")).toEqual([]);
    expect(parseToolList(42)).toEqual([]);
    expect(parseToolList(undefined)).toBeUndefined();
    expect(parseToolList(null)).toBeUndefined();
  });

  it("lets the nearest project definition replace a user one of the same name", () => {
    const user = join(root, "home", "agents");
    const project = join(root, "repo");
    const cwd = join(project, "src", "deep");
    mkdirSync(cwd, { recursive: true });
    agentFile(user, "reviewer.md", "name: reviewer\ndescription: user reviewer");
    agentFile(user, "writer.md", "name: writer\ndescription: user writer");
    agentFile(join(project, PROJECT_AGENTS_DIR), "reviewer.md", "name: reviewer\ndescription: project reviewer");
    const found = discoverAgents(cwd, user);
    expect(found.projectAgentsDir).toBe(join(project, PROJECT_AGENTS_DIR));
    expect(found.agents.map((agent) => `${agent.name}:${agent.source}:${agent.description}`).sort()).toEqual(["reviewer:project:project reviewer", "writer:user:user writer"]);
  });

  it("finds nothing when no directory exists", () => {
    expect(discoverAgents(root, join(root, "missing"))).toEqual({ agents: [], projectAgentsDir: undefined });
  });
});
