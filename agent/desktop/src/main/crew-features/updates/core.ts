import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import type { InstallKind, ReleaseNote } from "./types.js";

export type { InstallKind, ReleaseNote };

/** The only release feed Crew reads: our own desktop releases on GitHub. */
export const RELEASES_URL = "https://api.github.com/repos/experientiallabs/experiential/releases?per_page=30";
/** Desktop releases are tagged like this (see agent/desktop/scripts/release.mjs). */
export const TAG_PREFIX = "exp-code-desktop-v";
const SEMVER = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([a-zA-Z0-9]+(?:[.-][a-zA-Z0-9]+)*))?$/;

/** One published asset of a release, as the GitHub API lists it. */
export interface FeedAsset { name: string; url: string; size: number }
/** One desktop release, cleaned from the feed. */
export interface FeedRelease extends ReleaseNote { assets: FeedAsset[] }

/** Compares two release versions; prerelease versions sort below their release. Null when either is not a version. */
export function compareVersions(a: string, b: string): number | null {
  const left = SEMVER.exec(a), right = SEMVER.exec(b);
  if (!left || !right) return null;
  for (let index = 1; index <= 3; index += 1) {
    const difference = Number(left[index]) - Number(right[index]);
    if (difference) return Math.sign(difference);
  }
  const lp = left[4], rp = right[4];
  if (lp === rp) return 0;
  if (lp === undefined) return 1;
  if (rp === undefined) return -1;
  const lparts = lp.split(/[.-]/), rparts = rp.split(/[.-]/);
  for (let index = 0; index < Math.max(lparts.length, rparts.length); index += 1) {
    const l = lparts[index], r = rparts[index];
    if (l === undefined) return -1;
    if (r === undefined) return 1;
    const ln = /^\d+$/.test(l) ? Number(l) : null, rn = /^\d+$/.test(r) ? Number(r) : null;
    if (ln !== null && rn !== null) { if (ln !== rn) return Math.sign(ln - rn); continue; }
    if (ln !== null) return -1;
    if (rn !== null) return 1;
    if (l !== r) return l < r ? -1 : 1;
  }
  return 0;
}

const text = (value: unknown, limit: number) => typeof value === "string" ? value.slice(0, limit) : "";

/**
 * Reads the feed's JSON into our desktop releases: tags `exp-code-desktop-v<version>` only, drafts and
 * prereleases left out, newest first. Anything else in the repository's releases is ignored.
 */
export function parseFeed(json: unknown): FeedRelease[] {
  if (!Array.isArray(json)) throw new Error("The release feed is not a list.");
  const releases: FeedRelease[] = [];
  for (const entry of json.slice(0, 200)) {
    if (!entry || typeof entry !== "object") continue;
    const raw = entry as Record<string, unknown>;
    if (raw.draft === true || raw.prerelease === true || typeof raw.tag_name !== "string" || !raw.tag_name.startsWith(TAG_PREFIX)) continue;
    const version = raw.tag_name.slice(TAG_PREFIX.length);
    if (!SEMVER.test(version) || version.includes("-")) continue;
    const assets: FeedAsset[] = [];
    for (const asset of Array.isArray(raw.assets) ? raw.assets : []) {
      const value = asset as Record<string, unknown> | null;
      if (value && typeof value.name === "string" && typeof value.browser_download_url === "string") {
        assets.push({ name: value.name, url: value.browser_download_url, size: typeof value.size === "number" ? value.size : 0 });
      }
    }
    releases.push({ version, name: text(raw.name, 200) || version, body: text(raw.body, 20_000), publishedAt: typeof raw.published_at === "string" ? raw.published_at : null,
      url: typeof raw.html_url === "string" ? raw.html_url : null, assets });
  }
  return releases.sort((a, b) => compareVersions(b.version, a.version) ?? 0);
}

/** The installer this platform downloads. Null where Crew has no installer (Intel macOS, Windows, Linux on Arm). */
export function installKindFor(platform: string, arch: string, appImage: string | null | undefined): InstallKind | null {
  if (platform === "darwin" && arch === "arm64") return "dmg";
  if (platform === "linux" && arch === "x64") return appImage ? "appimage" : "deb";
  return null;
}

/** The asset name a release publishes for this kind (agent/desktop/scripts/distribution.mjs `assetNames`). */
export function assetName(version: string, kind: InstallKind): string {
  switch (kind) {
    case "dmg": return `exp-code-${version}-macos-arm64.dmg`;
    case "appimage": return `exp-code-${version}-linux-x64.AppImage`;
    case "deb": return `exp-code-${version}-linux-x64.deb`;
  }
}

/** The installer and its checksum file in a release, or null when either is missing. */
export function assetFor(release: FeedRelease, kind: InstallKind): { asset: FeedAsset; checksum: FeedAsset } | null {
  const name = assetName(release.version, kind);
  const asset = release.assets.find((entry) => entry.name === name);
  const checksum = release.assets.find((entry) => entry.name === `${name}.sha256`);
  return asset && checksum ? { asset, checksum } : null;
}

/** The newest release above the running version that ships an installer for this kind, or null. */
export function pickUpdate(releases: readonly FeedRelease[], current: string, kind: InstallKind | null): FeedRelease | null {
  let best: FeedRelease | null = null;
  for (const release of releases) {
    if ((compareVersions(release.version, current) ?? 0) <= 0) continue;
    if (kind && !assetFor(release, kind)) continue;
    if (!best || (compareVersions(release.version, best.version) ?? 0) > 0) best = release;
  }
  return best;
}

/** Why a checksum check failed. */
export type ChecksumProblem = "missing" | "malformed" | "name" | "mismatch";
export class ChecksumError extends Error {
  constructor(readonly problem: ChecksumProblem) { super(`Checksum check failed: ${problem}.`); }
}

/** Reads a `<hex>  <name>` checksum file and checks it names this asset. Throws `ChecksumError`. */
export function parseChecksum(content: string | null, name: string): string {
  if (content === null || !content.trim()) throw new ChecksumError("missing");
  const match = /^([0-9a-fA-F]{64}) [ *](.+?)\r?\n?$/.exec(content);
  if (!match) throw new ChecksumError("malformed");
  if (match[2] !== name) throw new ChecksumError("name");
  return match[1]!.toLowerCase();
}

export async function sha256File(path: string): Promise<string> {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(path)) hash.update(chunk as Buffer);
  return hash.digest("hex");
}

/** Fails closed: throws unless the file's sha256 equals the published one for exactly this asset name. */
export async function verifyFile(path: string, checksum: string | null, name: string): Promise<void> {
  const expected = parseChecksum(checksum, name);
  if (await sha256File(path) !== expected) throw new ChecksumError("mismatch");
}

/** Install when idle: the computer has been idle this long, and the window away this long. */
export const IDLE_SECONDS = 10 * 60;
export const AWAY_MS = 2 * 60 * 1000;

/** What to do with a downloaded update while "Install when idle" is on. */
export function idleDecision(input: {
  enabled: boolean; ready: boolean; kind: InstallKind | null; idleSeconds: number; awaySince: number | null; activeRuns: number; now: number;
}): "install" | "wait" | "never" {
  if (!input.enabled || !input.ready || input.kind !== "appimage") return "never";
  if (input.activeRuns > 0 || input.idleSeconds < IDLE_SECONDS) return "wait";
  if (input.awaySince === null || input.now - input.awaySince < AWAY_MS) return "wait";
  return "install";
}

/**
 * Whether "What's new" shows on this launch: only when an earlier launch recorded another version.
 * A fresh install (nothing recorded) shows nothing.
 */
export function whatsNewDue(lastRunVersion: string | null, current: string): boolean {
  return lastRunVersion !== null && lastRunVersion !== current;
}
