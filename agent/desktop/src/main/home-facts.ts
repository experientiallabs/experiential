import { execFile } from "node:child_process";
import { access, readdir, readFile, stat } from "node:fs/promises";
import { basename, isAbsolute, join, resolve } from "node:path";
import type { ProjectFacts } from "../home.js";

/** How long `git status` may take before the screen shows the folder without a change count. */
export const GIT_STATUS_MS = 1500;
/** The most of any one file (a manifest, HEAD) read for the facts. */
const READ_MAX = 256 * 1024;
const TOP_LEVEL_MAX = 2000;

async function readSmall(path: string): Promise<string | null> {
  try {
    const info = await stat(path);
    if (!info.isFile() || info.size > READ_MAX) return null;
    return await readFile(path, "utf8");
  } catch { return null; }
}

/** The git directory of a working tree: `.git` itself, or where a worktree's `.git` file points. */
async function gitDirectory(root: string): Promise<string | null> {
  const dotGit = join(root, ".git");
  try {
    const info = await stat(dotGit);
    if (info.isDirectory()) return dotGit;
    const pointer = /^gitdir:\s*(.+)$/m.exec(await readSmall(dotGit) ?? "")?.[1]?.trim();
    return pointer ? (isAbsolute(pointer) ? pointer : resolve(root, pointer)) : null;
  } catch { return null; }
}

/** The checked-out branch from HEAD, without running git; null when detached or not a repository. */
export async function gitBranch(root: string): Promise<string | null> {
  const directory = await gitDirectory(root);
  if (!directory) return null;
  const head = await readSmall(join(directory, "HEAD"));
  return /^ref: refs\/heads\/(.{1,200})$/m.exec(head ?? "")?.[1]?.trim() ?? null;
}

/**
 * A git that runs without asking anything: on macOS the /usr/bin/git stub opens an install dialog
 * when the developer tools are missing, so it is used only when they are installed.
 */
async function gitExecutable(): Promise<string | null> {
  const candidates = process.platform === "darwin"
    ? ["/opt/homebrew/bin/git", "/usr/local/bin/git", "/Library/Developer/CommandLineTools/usr/bin/git", "/Applications/Xcode.app/Contents/Developer/usr/bin/git"]
    : ["/usr/bin/git", "/usr/local/bin/git", "/bin/git"];
  for (const candidate of candidates) {
    try { await access(candidate); return candidate; } catch { /* Next. */ }
  }
  return null;
}

/** Counts uncommitted changes (`git status --porcelain` entries), or null when git is missing, slow or fails. */
export async function gitChanges(root: string, timeoutMs = GIT_STATUS_MS): Promise<number | null> {
  if (!await gitDirectory(root)) return null;
  const git = await gitExecutable();
  if (!git) return null;
  return new Promise((done) => {
    // Read-only: no optional index locks, no fsmonitor hook, no pager or prompts.
    execFile(git, ["-c", "core.fsmonitor=false", "--no-optional-locks", "status", "--porcelain=v1", "--untracked-files=normal"], {
      cwd: root, timeout: timeoutMs, maxBuffer: 2 * 1024 * 1024, windowsHide: true,
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: process.env.HOME ?? "", GIT_OPTIONAL_LOCKS: "0", GIT_TERMINAL_PROMPT: "0", LC_ALL: "C" },
    }, (error, stdout) => done(error ? null : String(stdout).split("\n").filter((line) => line.trim()).length));
  });
}

/** The command that runs the project's tests, from its manifests; null when none is set up. */
export async function testCommand(root: string, names: ReadonlySet<string>): Promise<string | null> {
  if (names.has("package.json")) {
    try {
      const manifest = JSON.parse(await readSmall(join(root, "package.json")) ?? "{}") as { scripts?: Record<string, unknown> };
      const script = manifest.scripts?.test;
      // npm init's placeholder is not a test suite.
      if (typeof script === "string" && script.trim() && !/no test specified/i.test(script)) {
        const runner = names.has("pnpm-lock.yaml") ? "pnpm" : names.has("yarn.lock") ? "yarn" : names.has("bun.lockb") || names.has("bun.lock") ? "bun run" : "npm";
        return `${runner} test`;
      }
    } catch { /* A damaged manifest says nothing. */ }
  }
  if (names.has("Cargo.toml")) return "cargo test";
  if (names.has("go.mod")) return "go test ./...";
  const pyproject = names.has("pyproject.toml") ? await readSmall(join(root, "pyproject.toml")) ?? "" : "";
  if (names.has("pytest.ini") || /\[tool\.pytest/.test(pyproject) || ((names.has("pyproject.toml") || names.has("setup.py")) && (names.has("tests") || names.has("test")))) return "pytest";
  for (const makefile of ["Makefile", "makefile", "GNUmakefile"]) {
    if (names.has(makefile) && /^test\s*:/m.test(await readSmall(join(root, makefile)) ?? "")) return "make test";
  }
  return null;
}

const MANIFESTS = ["package.json", "pyproject.toml", "setup.py", "Cargo.toml", "go.mod", "Gemfile", "pom.xml", "build.gradle", "composer.json", "Package.swift", "Makefile"];

/** The facts of a project folder the empty screen turns into starters. Bounded: top-level names, small files, one short `git status`. */
export async function projectFacts(root: string): Promise<ProjectFacts> {
  let names: Set<string>;
  try { names = new Set((await readdir(root)).slice(0, TOP_LEVEL_MAX)); } catch { names = new Set(); }
  const [branch, changes, tests] = await Promise.all([gitBranch(root), gitChanges(root), testCommand(root, names)]);
  return { name: basename(root), branch, changes, tests, code: MANIFESTS.some((name) => names.has(name)), readme: [...names].some((name) => /^readme(\.[a-z]+)?$/i.test(name)) };
}
