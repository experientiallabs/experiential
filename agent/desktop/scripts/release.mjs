import { execFileSync } from "node:child_process";
import { appendFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { validateVersion, verifiedReleaseAssets } from "./distribution.mjs";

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
  await writeFile(notes, [
    `EXP Code desktop ${version}`,
    "",
    "- Apple Silicon macOS: DMG and ZIP containing the signed and notarized app. Drag EXP Code to Applications.",
    "- Linux x64: AppImage and Debian package. A desktop session, Bash, and an unlocked system secret store are required.",
    "- Sign in with Experiential to use the remote gateway; files and commands run locally.",
    "- Updates are manual. Download and install a newer release to update.",
    "",
    `Source commit: ${sha}`,
    "Each installer has a SHA-256 checksum. Verify the download before installation.",
    "",
  ].join("\n"));
  // Explicit asset paths avoid uploading build configuration, logs, or temporary credentials.
  execFileSync("gh", ["release", "create", tag, "--repo", process.env.GITHUB_REPOSITORY,
    "--draft", "--verify-tag", "--latest=false", "--title", `EXP Code desktop ${version}`,
    "--notes-file", notes, ...(version.includes("-") ? ["--prerelease"] : []), ...assets], { stdio: "inherit" });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
