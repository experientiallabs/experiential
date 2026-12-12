import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { chromeProfileEndpoint } from "./chrome-profile.js";

it("opens the last used regular Chrome profile and keeps its directory in a single URL segment", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-code-profile-"));
  try {
    expect(await chromeProfileEndpoint(root)).toBe("extension://chrome/Default");
    for (const name of ["Profile 2", "Work & research"]) {
      await writeFile(join(root, "Local State"), JSON.stringify({ profile: { last_used: name } }));
      expect(await chromeProfileEndpoint(root)).toBe("extension://chrome/" + encodeURIComponent(name));
    }
    for (const name of ["../other", "Guest Profile", "System Profile"]) {
      await writeFile(join(root, "Local State"), JSON.stringify({ profile: { last_used: name } }));
      await expect(chromeProfileEndpoint(root)).rejects.toThrow("regular Chrome profile");
    }
  } finally { await rm(root, { recursive: true, force: true }); }
});
