/**
 * The bundled Agent Skills and their companion files under `agent/skills/<name>/`.
 *
 * An installed package reads them from its own `skills/` directory. The single-file runner bundle
 * carries their text instead (injected at bundle time as `__EXP_CODE_SKILLS__`) and writes them to
 * a directory on first use, so Pi discovers both the same way.
 */

import { createHash } from "node:crypto";
import { chmodSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

type SkillBundle = Record<string, Record<string, string>>;
declare const __EXP_CODE_SKILLS__: SkillBundle | undefined;

/** Skill text embedded by the runner bundle, or undefined in an installed package. */
function embeddedSkills(): SkillBundle | undefined {
  return typeof __EXP_CODE_SKILLS__ === "undefined" ? undefined : __EXP_CODE_SKILLS__;
}

/** The package's `skills/` directory (two levels above both `src/extension` and `dist/extension`). */
export function packageSkillsDir(): string {
  return fileURLToPath(new URL("../../skills", import.meta.url));
}

/** Include each skill's Markdown and the text resources stored alongside it. */
export function readSkills(dir: string): SkillBundle {
  const skills: SkillBundle = {};
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isDirectory() || entry.name.startsWith(".")) continue;
    const folder = join(dir, entry.name);
    const files = readdirSync(folder, { withFileTypes: true }).filter((file) => file.isFile() && !file.name.startsWith("."));
    if (files.some((file) => file.name === "SKILL.md")) {
      skills[entry.name] = Object.fromEntries(files.map((file) => [file.name, readFileSync(join(folder, file.name), "utf8")]));
    }
  }
  return skills;
}

/**
 * Refuse a skills directory someone else could have planted or can change: it must be ours and
 * writable by nobody else. A skill is instructions the model follows, so a writable one is a way
 * to steer the agent.
 */
function assertTrusted(path: string): void {
  const stats = lstatSync(path);
  const uid = process.getuid?.();
  if (stats.isSymbolicLink() || (uid !== undefined && stats.uid !== uid) || (stats.mode & 0o022) !== 0) {
    throw new Error(`refusing skills directory ${path}: it must be owned by this process and writable by nobody else`);
  }
}

/** A root others can add to only if it is sticky (like /tmp): nobody can replace our entries. */
function assertSafeRoot(path: string): void {
  const stats = lstatSync(path);
  if (stats.isSymbolicLink() || ((stats.mode & 0o022) !== 0 && (stats.mode & 0o1000) === 0)) {
    throw new Error(`refusing skills root ${path}: others can write to it`);
  }
}

/**
 * Write a skill map under `root`, in a directory named by its content so updates never mix. The
 * skills are world-readable (the model's tools may run as another account) and writable only by us.
 * The root is judged by the directory it resolves to: on macOS the temporary directory without
 * TMPDIR is `/tmp`, a symbolic link to the sticky `/private/tmp`.
 */
export function materializeSkills(skills: SkillBundle, requestedRoot: string): string {
  const digest = createHash("sha256").update(JSON.stringify(skills)).digest("hex").slice(0, 16);
  mkdirSync(requestedRoot, { recursive: true, mode: 0o755 });
  const root = realpathSync(requestedRoot);
  const dir = join(root, `exp-code-skills-${digest}`);
  assertSafeRoot(root);
  if (existsSync(dir)) {
    assertTrusted(dir);
    return dir;
  }
  const staging = mkdtempSync(`${dir}.`);
  try {
    for (const [name, files] of Object.entries(skills)) {
      const folder = join(staging, name);
      mkdirSync(folder, { mode: 0o755 });
      chmodSync(folder, 0o755);
      for (const [filename, text] of Object.entries(files)) {
        const file = join(folder, filename);
        writeFileSync(file, text, { mode: 0o644 });
        chmodSync(file, 0o644);
      }
    }
    chmodSync(staging, 0o755);
    renameSync(staging, dir);
  } catch (error) {
    rmSync(staging, { force: true, recursive: true });
    const code = (error as NodeJS.ErrnoException).code;
    if ((code !== "ENOTEMPTY" && code !== "EEXIST") || !existsSync(dir)) throw error;
    assertTrusted(dir);
  }
  return dir;
}

/** The directory Pi should discover the bundled skills in. */
export function resolveSkillsDir(materializeRoot: string = tmpdir()): string {
  const embedded = embeddedSkills();
  return embedded === undefined ? packageSkillsDir() : materializeSkills(embedded, materializeRoot);
}
