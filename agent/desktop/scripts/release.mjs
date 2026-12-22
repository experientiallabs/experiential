import { execFileSync } from "node:child_process";
import { appendFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { assetNames, validateVersion, verifiedReleaseAssets } from "./distribution.mjs";

export function resolveReleaseTag(tag, cwd = process.cwd()) {
  if (typeof tag !== "string" || !tag.startsWith("exp-code-desktop-v")) throw new Error("Use an exp-code-desktop-v<version> tag.");
  const version = validateVersion(tag.slice("exp-code-desktop-v".length));
  const git = (...args) => execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
  const sha = git("rev-parse", "--verify", `refs/tags/${tag}^{commit}`);
  git("merge-base", "--is-ancestor", sha, "refs/remotes/origin/main");
  const manifest = JSON.parse(git("show", `${sha}:agent/desktop/package.json`));
  if (manifest.version !== version) throw new Error("The desktop tag must match agent/desktop/package.json at that commit.");
  return { sha, version };
}

/**
 * The version's own notes, `agent/desktop/release-notes/<version>.md` at the release commit, or null
 * when that version has none.
 */
export function releaseChanges(sha, version, cwd = process.cwd()) {
  const path = `agent/desktop/release-notes/${validateVersion(version)}.md`;
  try {
    execFileSync("git", ["cat-file", "-e", `${sha}:${path}`], { cwd, stdio: "ignore" });
  } catch {
    return null;
  }
  return execFileSync("git", ["show", `${sha}:${path}`], { cwd, encoding: "utf8" }).trim() || null;
}

async function main() {
  const [command, tag, expectedSha, directory] = process.argv.slice(2);
  if (!["resolve", "draft"].includes(command)) throw new Error("Use release.mjs resolve <tag> or draft <tag> <sha> <asset-directory>.");
  const { sha, version } = resolveReleaseTag(tag);
  if (command === "resolve") {
    if (!process.env.GITHUB_OUTPUT) throw new Error("Run tag resolution from the GitHub release workflow.");
    await appendFile(process.env.GITHUB_OUTPUT, `sha=${sha}\nversion=${version}\n`);
    return;
  }
  if (process.env.GITHUB_REF !== "refs/heads/main" || !process.env.GITHUB_REPOSITORY) throw new Error("Draft releases must run from main in GitHub Actions.");
  if (!expectedSha || sha !== expectedSha || execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim() !== sha) {
    throw new Error("The tag changed or the checkout does not match the verified release commit.");
  }
  const assets = await verifiedReleaseAssets(resolve(directory), version);
  const notes = join(resolve(directory), "RELEASE_NOTES.md");
  const repository = `https://github.com/${process.env.GITHUB_REPOSITORY}`;
  const download = (label, name) => `[${label}](${repository}/releases/download/${tag}/${name}) ([SHA-256](${repository}/releases/download/${tag}/${name}.sha256))`;
  const [dmg, zip] = assetNames(version, "darwin");
  const [appImage, deb] = assetNames(version, "linux");
  const changes = releaseChanges(sha, version);
  await writeFile(notes, [
    `Exp Desktop ${version}`,
    "",
    ...changes ? ["## What's new", "", changes, "", "## Download", ""] : [],
    "Choose an installer for your computer. Exp Desktop includes the exp-code agent and its runtime.",
    "",
    "| Platform | Download |",
    "| --- | --- |",
    `| macOS, Apple Silicon | ${download("DMG", dmg)} or ${download("ZIP", zip)} |`,
    `| Linux, Debian/Ubuntu x64 | ${download("Debian package", deb)} |`,
    `| Linux, x64 | ${download("AppImage", appImage)} |`,
    "",
    "- On macOS, open the DMG and drag the signed and notarized Exp Desktop app to Applications.",
    "- On Linux, install the Debian package or make the AppImage executable and open it. A desktop session, Bash, and an unlocked system secret store are required.",
    "- Open Exp Desktop, sign in with Experiential, choose a folder, and select a model. Files and commands run locally; model requests use the remote gateway.",
    "- Updates are manual. Download and install a newer release to update.",
    "- Upgrading on macOS from 0.2.0 or earlier: the app is now Exp Desktop.app, so it lands beside the old exp-code app instead of replacing it. Your conversations, settings and sign-in carry over. You can delete the old exp-code app from Applications.",
    "",
    `[Installation guide](${repository}/blob/main/docs/reference/exp-code-desktop.md#download-and-install)`,
    "",
    `Source commit: ${sha}`,
    "Each installer has a SHA-256 checksum. Verify the download before installation.",
    "",
  ].join("\n"));
  // Explicit asset paths avoid uploading build configuration, logs, or temporary credentials.
  execFileSync("gh", ["release", "create", tag, "--repo", process.env.GITHUB_REPOSITORY,
    "--draft", "--verify-tag", "--latest=false", "--title", `Exp Desktop ${version}`,
    "--notes-file", notes, ...(version.includes("-") ? ["--prerelease"] : []), ...assets], { stdio: "inherit" });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
