import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { listWorkFiles, MAX_LISTED_FILES } from "./files.js";

vi.mock("node:fs/promises", async (importOriginal) => {
  const fs = await importOriginal<typeof import("node:fs/promises")>();
  return {
    ...fs,
    async readdir(directory: string, options: { withFileTypes: true }) {
      // Exercise the directory-first traversal on filesystems with any native entry order.
      const entries = await fs.readdir(directory, options);
      return entries.sort((a, b) => a.name.localeCompare(b.name));
    }
  };
});

it("shares the file limit across an artifact directory and its siblings", async () => {
  const workDir = await mkdtemp(join(tmpdir(), "exp-code-runner-files-"));
  try {
    const artifacts = join(workDir, "artifacts");
    await mkdir(artifacts);
    for (let index = 0; index < MAX_LISTED_FILES; index += 1) {
      await writeFile(join(artifacts, `report-${index}.json`), "{}");
    }
    const summary = "z-summary.md";
    await writeFile(join(workDir, summary), "Completed");

    const files = await listWorkFiles(workDir);

    expect(files).toHaveLength(MAX_LISTED_FILES);
    expect(files.map((file) => file.path)).not.toContain(summary);
  } finally {
    await rm(workDir, { recursive: true, force: true });
  }
});
