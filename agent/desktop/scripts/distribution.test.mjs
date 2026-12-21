import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtemp, mkdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { assetNames, buildConfiguration, verifiedReleaseAssets, writeChecksums } from "./distribution.mjs";
import { resolveReleaseTag } from "./release.mjs";

test("release signing fails closed before building, and previews never select an identity", () => {
  const options = { root: "/preview", manifest: { version: "0.1.0", devDependencies: { electron: "45.5.0" } }, installers: true, release: true, platform: "darwin", arch: "arm64", env: {} };
  assert.throws(() => buildConfiguration(options), /CSC_LINK/);
  options.env = { CSC_LINK: "certificate", CSC_KEY_PASSWORD: "test-only", APPLE_API_KEY: "key", APPLE_API_KEY_ID: "id" };
  assert.throws(() => buildConfiguration(options), /APPLE_API_ISSUER/);
  const preview = buildConfiguration({ ...options, release: false });
  assert.equal(preview.mac.identity, null);
  assert.match(preview.mac.extendInfo.NSMicrophoneUsageDescription, /dictation, calls and show-and-tell/);
  assert.match(preview.mac.entitlements, /entitlements\.mac\.plist$/);
  // The macOS bundle, its helpers and the menu bar read Exp Desktop through Builder's product name, never
  // hand-patched Info.plist name keys (extendInfo only carries the permission lines). The identifier and release file names carry over unchanged.
  assert.equal(preview.productName, "Exp Desktop");
  assert.equal(preview.mac.extendInfo.CFBundleName, undefined);
  assert.equal(preview.appId, "ai.experientiallabs.exp-code");
  assert.equal(preview.mac.artifactName, "exp-code-${version}-macos-${arch}.${ext}");
  // Linux keeps its package layout (/opt/exp-code, the exp-code-desktop binary); the launcher reads Exp Desktop.
  const linux = buildConfiguration({ ...options, release: false, platform: "linux", arch: "x64" });
  assert.equal(linux.productName, "exp-code");
  assert.equal(linux.linux.executableName, "exp-code-desktop");
  assert.equal(linux.linux.desktop.entry.Name, "Exp Desktop");
  assert.equal(linux.linux.artifactName, "exp-code-${version}-linux-x64.${ext}");
  assert.equal(preview.mac.notarize, false);
  // macOS shows these when it asks for the permissions computer use and voice need.
  for (const key of ["NSScreenCaptureUsageDescription", "NSAccessibilityUsageDescription", "NSAppleEventsUsageDescription", "NSMicrophoneUsageDescription"]) assert.match(preview.mac.extendInfo[key], /\w/);
  const signed = buildConfiguration({ ...options, env: { ...options.env, APPLE_API_ISSUER: "issuer" } });
  assert.equal(signed.forceCodeSigning, true);
  assert.equal(signed.mac.notarize, true);
  assert.throws(() => buildConfiguration({ ...options, platform: "win32" }), /Apple Silicon/);
  assert.throws(() => buildConfiguration({ ...options, arch: "x64" }), /Apple Silicon/);
});

test("only complete verified assets can be attached, never unrelated output", async (t) => {
  const directory = await mkdtemp(join(tmpdir(), "desktop-assets-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  await writeFile(join(directory, "private-build-data.txt"), "must not upload");
  for (const platform of ["darwin", "linux"]) {
    for (const name of assetNames("0.1.0", platform)) await writeFile(join(directory, name), `fixture:${name}`);
    await writeChecksums(directory, "0.1.0", platform);
  }
  const files = await verifiedReleaseAssets(directory, "0.1.0");
  assert.equal(files.length, 8);
  assert.ok(files.every((file) => !file.includes("private-build")));
  const dmg = join(directory, assetNames("0.1.0", "darwin")[0]);
  await writeFile(dmg, "tampered");
  await assert.rejects(verifiedReleaseAssets(directory, "0.1.0"), /Checksum mismatch/);
  await rm(dmg);
  await symlink(join(directory, "private-build-data.txt"), dmg);
  await assert.rejects(verifiedReleaseAssets(directory, "0.1.0"), /regular files/);
  await rm(dmg);
  await assert.rejects(verifiedReleaseAssets(directory, "0.1.0"), /ENOENT/);
  assert.throws(() => assetNames("../../secret", "darwin"), /release version/);
});

test("release preparation checks main ancestry and version, then creates only a draft with verified assets", async (t) => {
  const cwd = await mkdtemp(join(tmpdir(), "desktop-tag-"));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  const git = (...args) => execFileSync("git", args, { cwd, encoding: "utf8", env: { ...process.env, GIT_CONFIG_NOSYSTEM: "1", GIT_CONFIG_GLOBAL: "/dev/null" }, stdio: ["ignore", "pipe", "pipe"] }).trim();
  git("init", "-b", "main");
  git("config", "user.name", "Release test");
  git("config", "user.email", "release-test@example.invalid");
  await mkdir(join(cwd, "agent/desktop"), { recursive: true });
  await writeFile(join(cwd, "agent/desktop/package.json"), '{"version":"0.1.0"}');
  await mkdir(join(cwd, "agent/desktop/release-notes"));
  await writeFile(join(cwd, "agent/desktop/release-notes/0.1.0.md"), "- Fixture change one.\n");
  git("add", "."); git("commit", "-m", "Release fixture");
  const sha = git("rev-parse", "HEAD");
  git("update-ref", "refs/remotes/origin/main", sha);
  git("tag", "exp-code-desktop-v0.1.0");
  assert.deepEqual(resolveReleaseTag("exp-code-desktop-v0.1.0", cwd), { sha, version: "0.1.0" });
  const assets = join(cwd, "assets");
  const bin = join(cwd, "bin");
  await mkdir(assets); await mkdir(bin);
  for (const platform of ["darwin", "linux"]) {
    for (const name of assetNames("0.1.0", platform)) await writeFile(join(assets, name), "installer fixture");
    await writeChecksums(assets, "0.1.0", platform);
  }
  const recorded = join(cwd, "gh-arguments.json");
  await writeFile(join(bin, "gh"), '#!/usr/bin/env node\nrequire("node:fs").writeFileSync(process.env.ARGS_FILE, JSON.stringify(process.argv.slice(2)));\n', { mode: 0o755 });
  const cli = fileURLToPath(new URL("./release.mjs", import.meta.url));
  const env = { ...process.env, PATH: `${bin}:${process.env.PATH}`, ARGS_FILE: recorded, GITHUB_REF: "refs/heads/main", GITHUB_REPOSITORY: "example/fixture", GH_TOKEN: "", GITHUB_TOKEN: "" };
  const draft = (commit, environment = env) => execFileSync(process.execPath, [cli, "draft", "exp-code-desktop-v0.1.0", commit, assets], { cwd, env: environment, stdio: "pipe" });
  draft(sha);
  const args = JSON.parse(await readFile(recorded, "utf8"));
  assert.deepEqual(args.slice(0, 3), ["release", "create", "exp-code-desktop-v0.1.0"]);
  assert.ok(args.includes("--draft") && args.includes("--verify-tag") && args.includes("--latest=false"));
  assert.deepEqual(args.slice(-8), await verifiedReleaseAssets(assets, "0.1.0"));
  const notes = await readFile(join(assets, "RELEASE_NOTES.md"), "utf8");
  const downloads = [...notes.matchAll(/https:\/\/github\.com\/example\/fixture\/releases\/download\/exp-code-desktop-v0\.1\.0\/([^\s)]+)/g)].map((match) => match[1]);
  assert.deepEqual(downloads.sort(), args.slice(-8).map((file) => basename(file)).sort());
  assert.match(notes, /You can delete the old exp-code app from Applications\./);
  assert.match(notes, /## What's new\n\n- Fixture change one\.\n\n## Download/);
  await rm(recorded);
  assert.throws(() => draft("0".repeat(40)));
  assert.throws(() => draft(sha, { ...env, GITHUB_REF: "refs/heads/topic" }));
  await writeFile(join(assets, assetNames("0.1.0", "linux")[0]), "altered installer");
  assert.throws(() => draft(sha));
  await assert.rejects(readFile(recorded), /ENOENT/);
  git("tag", "exp-code-desktop-v0.2.0");
  assert.throws(() => resolveReleaseTag("exp-code-desktop-v0.2.0", cwd), /must match/);
  assert.throws(() => resolveReleaseTag("exp-code-v0.1.0", cwd), /desktop/);
  await writeFile(join(cwd, "agent/desktop/package.json"), '{"version":"0.3.0"}');
  git("add", "."); git("commit", "-m", "Unmerged fixture");
  git("tag", "exp-code-desktop-v0.3.0");
  assert.throws(() => resolveReleaseTag("exp-code-desktop-v0.3.0", cwd));
});
