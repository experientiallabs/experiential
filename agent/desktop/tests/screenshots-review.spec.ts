import { test } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

test("captures synthetic desktop review examples for the CI preview artifact", () => {
  test.skip(!process.env.GITHUB_ACTIONS || !process.env.EXP_DESKTOP_EXECUTABLE, "Captured once on each hosted installer runner");
  const bundle = resolve("out/EXP-Code-review-screenshots.zip");
  if (existsSync(bundle)) return;
  const repo = resolve("../..");
  const output = mkdtempSync(join(tmpdir(), "exp-code-review-"));
  try {
    for (const mode of ["combined", "archive", "models", "temporary"]) {
      execFileSync(process.execPath, [join(repo, "review/capture.cjs"), repo, output, mode], { stdio: "inherit", timeout: 45000 });
    }
    execFileSync("zip", ["-q", bundle, ...readdirSync(output).filter((name) => name.endsWith(".png"))], { cwd: output });
  } finally {
    rmSync(output, { recursive: true, force: true });
  }
});
