import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, readFileSync, realpathSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { materializeSkills, packageSkillsDir, readSkills, resolveSkillsDir } from "./skills.js";

let dir: string;
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "exp-code-skills-"));
});
afterEach(() => rm(dir, { recursive: true, force: true }));

describe("bundled skills", () => {
  it("ships the document, data and coding skills in Agent Skills format", () => {
    const skills = readSkills(packageSkillsDir());
    expect(Object.keys(skills).sort()).toEqual(["charts", "ci-runners-migration", "data-analysis", "docx", "pdf", "pptx", "xlsx"]);
    for (const [name, files] of Object.entries(skills)) {
      const frontmatter = /^---\n([\s\S]*?)\n---\n/.exec(files["SKILL.md"]!)?.[1] ?? "";
      expect(frontmatter).toMatch(new RegExp(`^name: ${name}$`, "m"));
      const description = /^description: (.+)$/m.exec(frontmatter)?.[1] ?? "";
      expect(description.length).toBeGreaterThan(40);
      expect(description.length).toBeLessThanOrEqual(1024);
      expect(name).toMatch(/^[a-z0-9]+(-[a-z0-9]+)*$/);
    }
  });

  it("uses the package directory when skills are not embedded", () => {
    expect(resolveSkillsDir(dir)).toBe(packageSkillsDir());
  });

  it("materializes embedded skills into a content-addressed directory", () => {
    const skills = { docx: { "SKILL.md": "---\nname: docx\n---\n" } };
    const first = materializeSkills(skills, dir);
    expect(readFileSync(join(first, "docx", "SKILL.md"), "utf8")).toContain("name: docx");
    expect(materializeSkills(skills, dir)).toBe(first);
    const second = materializeSkills({ docx: { ...skills.docx, "template.txt": "New template" } }, dir);
    expect(second).not.toBe(first);
    expect(existsSync(second)).toBe(true);
  });

  it("preserves the CI estimator, infrastructure templates and license in the standalone runner", () => {
    const skills = readSkills(packageSkillsDir());
    const name = "ci-runners-migration";
    const expected = ["LICENSE", "SKILL.md", "ci-runner-reclaim-retry.yml", "estimate_ci_savings.py", "fetch_upstream.sh", "main.tf", "runner-image.pkr.hcl", "variables.tf"];
    expect(Object.keys(skills[name]!).sort()).toEqual(expected);
    const folder = join(materializeSkills(skills, dir), name);
    for (const file of expected) {
      expect(readFileSync(join(folder, file))).toEqual(readFileSync(join(packageSkillsDir(), name, file)));
    }
  });

  it("projects CI costs only when every matching run fits in the sample", () => {
    writeFileSync(join(dir, "gh"), [
      "#!/bin/sh",
      'case "$2" in',
      '  */jobs\\?*filter=all*) printf "%s\\n" "$TEST_ALL_ATTEMPTS" ;;',
      '  */jobs\\?*) printf "%s\\n" "$TEST_LATEST_ATTEMPT" ;;',
      '  *) printf "%s\\n" "$TEST_RUNS" ;;',
      "esac",
    ].join("\n"), { mode: 0o755 });
    const script = join(packageSkillsDir(), "ci-runners-migration", "estimate_ci_savings.py");
    const runs = [{ id: 1, name: "CI" }, { id: 2, name: "CI" }];
    const job = { labels: [], started_at: "2026-01-01T00:00:00Z", completed_at: "2026-01-01T00:01:00Z" };
    const retry = { labels: [], started_at: "2026-01-01T02:00:00Z", completed_at: "2026-01-01T02:01:00Z" };
    const estimate = (total: number, limit: number) => spawnSync(
      "python3", [script, "--repo", "test/project", "--max-runs", String(limit)], {
        encoding: "utf8",
        env: {
          ...process.env,
          PATH: [dir, process.env.PATH].join(delimiter),
          TEST_RUNS: JSON.stringify({ total_count: total, workflow_runs: runs }),
          TEST_ALL_ATTEMPTS: JSON.stringify({ total_count: 2, jobs: [job, retry] }),
          TEST_LATEST_ATTEMPT: JSON.stringify({ total_count: 1, jobs: [retry] }),
        },
      },
    );

    const complete = estimate(2, 2);
    expect(complete.status).toBe(0);
    expect(complete.stdout).toContain("2 runs, 4 jobs over 7 days");
    expect(complete.stdout).toContain("minutes: 8 in the window");
    expect(complete.stdout).toContain("cost per month");
    for (const [total, limit] of [[2, 1], [1001, 3000]] as const) {
      const incomplete = estimate(total, limit);
      expect(incomplete.status).toBe(1);
      expect(incomplete.stderr).toContain("exceeding the");
      expect(incomplete.stdout).toBe("");
    }
  });

  it("makes skills readable by every account and writable by none, for a runner whose tools run as another user", () => {
    const skillsDir = materializeSkills({ pptx: { "SKILL.md": "---\nname: pptx\n---\n" } }, join(dir, "share"));
    expect(statSync(skillsDir).mode & 0o777).toBe(0o755);
    expect(statSync(join(skillsDir, "pptx")).mode & 0o777).toBe(0o755);
    expect(statSync(join(skillsDir, "pptx", "SKILL.md")).mode & 0o777).toBe(0o644);
  });

  it("refuses a skills directory others can change (a planted skill would steer the agent)", () => {
    const skills = { pptx: { "SKILL.md": "---\nname: pptx\n---\n" } };
    const planted = materializeSkills(skills, join(dir, "a"));
    chmodSync(planted, 0o777);
    expect(() => materializeSkills(skills, join(dir, "a"))).toThrow(/refusing skills directory/);
    mkdirSync(join(dir, "open"), { mode: 0o777 });
    chmodSync(join(dir, "open"), 0o777);
    expect(() => materializeSkills(skills, join(dir, "open"))).toThrow(/refusing skills root/);
    // A sticky shared root (like /tmp) is fine: nobody can replace our entries in it.
    mkdirSync(join(dir, "sticky"));
    chmodSync(join(dir, "sticky"), 0o1777);
    expect(existsSync(materializeSkills(skills, join(dir, "sticky")))).toBe(true);
    // A link to an open directory is judged by where it points.
    symlinkSync(join(dir, "open"), join(dir, "to-open"));
    expect(() => materializeSkills(skills, join(dir, "to-open"))).toThrow(/refusing skills root/);
  });

  it("accepts a root that is a link to a safe directory, as /tmp is on macOS", () => {
    mkdirSync(join(dir, "sticky"));
    chmodSync(join(dir, "sticky"), 0o1777);
    symlinkSync(join(dir, "sticky"), join(dir, "tmp"));
    const skillsDir = materializeSkills({ pdf: { "SKILL.md": "---\nname: pdf\n---\n" } }, join(dir, "tmp"));
    expect(skillsDir.startsWith(realpathSync(join(dir, "sticky")))).toBe(true);
    expect(readFileSync(join(skillsDir, "pdf", "SKILL.md"), "utf8")).toContain("name: pdf");
  });
});
