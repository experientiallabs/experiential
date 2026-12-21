import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { bundleOf, LEGACY_HINT_MARKER, legacyBundleToMention, markLegacyHintShown } from "./legacy-bundle.js";

let root: string;
let applications: string;
let profile: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "legacy-bundle-"));
  applications = join(root, "Applications");
  profile = join(root, "EXP Code");
  await mkdir(applications); await mkdir(profile);
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

async function bundle(name: string, identifier = "ai.experientiallabs.exp-code"): Promise<string> {
  const path = join(applications, name);
  await mkdir(join(path, "Contents"), { recursive: true });
  await writeFile(join(path, "Contents/Info.plist"), `<?xml version="1.0"?><plist version="1.0"><dict>\n<key>CFBundleIdentifier</key>\n  <string>${identifier}</string>\n</dict></plist>`);
  return path;
}
const search = () => ({ applicationFolders: [applications], currentBundle: join(applications, "Exp Desktop.app"), dataDirectory: profile });

describe("legacyBundleToMention", () => {
  it("finds the 0.2.0 bundle until the hint is recorded as shown, and leaves the bundle in place", async () => {
    const old = await bundle("exp-code.app");
    await bundle("Exp Desktop.app");
    expect(await legacyBundleToMention(search())).toBe(old);
    // Until the hint is actually shown, a later launch still finds it.
    expect(await legacyBundleToMention(search())).toBe(old);
    await markLegacyHintShown(profile, old);
    expect(JSON.parse(await readFile(join(profile, LEGACY_HINT_MARKER), "utf8")).bundle).toBe(old);
    expect(await legacyBundleToMention(search())).toBeNull();
    expect((await readdir(applications)).sort()).toEqual(["Exp Desktop.app", "exp-code.app"]);
  });
  it("finds the bundle releases before 0.2.0 installed", async () => {
    const old = await bundle("EXP Code.app");
    expect(await legacyBundleToMention(search())).toBe(old);
  });
  it("stays quiet when there is no old bundle, and keeps looking on later launches", async () => {
    expect(await legacyBundleToMention(search())).toBeNull();
    const old = await bundle("exp-code.app");
    expect(await legacyBundleToMention(search())).toBe(old);
  });
  it("ignores another app that happens to use the name, and never reports the running bundle", async () => {
    await bundle("exp-code.app", "com.example.other");
    expect(await legacyBundleToMention(search())).toBeNull();
    const running = await bundle("EXP Code.app");
    expect(await legacyBundleToMention({ ...search(), currentBundle: running })).toBeNull();
    // A renamed copy of the running app that differs only in case is still the running app.
    expect(await legacyBundleToMention({ ...search(), currentBundle: join(applications, "exp code.app") })).toBeNull();
  });
});

describe("bundleOf", () => {
  it("maps the executable to its bundle", () => {
    expect(bundleOf("/Applications/Exp Desktop.app/Contents/MacOS/Exp Desktop")).toBe("/Applications/Exp Desktop.app");
  });
});
