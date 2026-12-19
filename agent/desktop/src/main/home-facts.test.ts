import { execFileSync } from "node:child_process";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { gitBranch, projectFacts, testCommand } from "./home-facts.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "home-facts-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

const git = (...args: string[]) => execFileSync("git", ["-c", "user.email=t@example.com", "-c", "user.name=t", "-c", "commit.gpgsign=false", ...args], { cwd: root, stdio: "ignore" });

describe("projectFacts", () => {
  it("reads the branch, counts uncommitted changes, and finds the test command and README", async () => {
    await writeFile(join(root, "package.json"), JSON.stringify({ scripts: { test: "vitest run" } }));
    await writeFile(join(root, "README.md"), "# acme");
    git("init", "-q", "-b", "feat/login");
    git("add", "."); git("commit", "-q", "-m", "first");
    await writeFile(join(root, "index.js"), "x");
    await writeFile(join(root, "README.md"), "# acme api");
    const facts = await projectFacts(root);
    expect(facts).toMatchObject({ branch: "feat/login", changes: 2, tests: "npm test", code: true, readme: true });
  });
  it("is quiet about a plain folder", async () => {
    await mkdir(join(root, "notes"));
    const facts = await projectFacts(root);
    expect(facts).toMatchObject({ branch: null, changes: null, tests: null, code: false, readme: false });
  });
  it("follows a worktree's .git file to its branch", async () => {
    await mkdir(join(root, "real"));
    await writeFile(join(root, "real", "HEAD"), "ref: refs/heads/desktop-steer\n");
    await writeFile(join(root, ".git"), "gitdir: real\n");
    expect(await gitBranch(root)).toBe("desktop-steer");
    await writeFile(join(root, "real", "HEAD"), "4b825dc642cb6eb9a060e54bf8d69288fbee4904\n");
    expect(await gitBranch(root)).toBeNull();
  });
});

describe("testCommand", () => {
  it("knows npm's placeholder, other package managers, Python, Make and more", async () => {
    await writeFile(join(root, "package.json"), JSON.stringify({ scripts: { test: "echo \"Error: no test specified\" && exit 1" } }));
    expect(await testCommand(root, new Set(["package.json"]))).toBeNull();
    await writeFile(join(root, "package.json"), JSON.stringify({ scripts: { test: "jest" } }));
    expect(await testCommand(root, new Set(["package.json", "pnpm-lock.yaml"]))).toBe("pnpm test");
    await writeFile(join(root, "pyproject.toml"), "[tool.pytest.ini_options]\n");
    expect(await testCommand(root, new Set(["pyproject.toml"]))).toBe("pytest");
    await writeFile(join(root, "Makefile"), "build:\n\tcc x.c\ntest: build\n\t./run\n");
    expect(await testCommand(root, new Set(["Makefile"]))).toBe("make test");
    expect(await testCommand(root, new Set(["Cargo.toml"]))).toBe("cargo test");
  });
});
