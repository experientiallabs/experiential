import { createHash } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { AWAY_MS, assetFor, assetName, ChecksumError, compareVersions, IDLE_SECONDS, idleDecision, installKindFor, parseChecksum, parseFeed, pickUpdate, verifyFile, whatsNewDue } from "./core.js";

const release = (tag: string, extra: Record<string, unknown> = {}, kinds: Array<"dmg" | "deb" | "appimage"> = ["dmg", "deb", "appimage"]) => {
  const version = tag.replace("exp-code-desktop-v", "");
  const names = kinds.flatMap((kind) => { const name = assetName(version, kind); return [name, `${name}.sha256`]; });
  return { tag_name: tag, name: `exp-code ${version}`, body: `Notes ${version}`, draft: false, prerelease: false, published_at: "2026-12-01T00:00:00Z",
    assets: names.map((name) => ({ name, browser_download_url: `https://github.com/experientiallabs/experiential/releases/download/${tag}/${name}`, size: 10 })), ...extra };
};

describe("versions", () => {
  it("orders release versions numerically and prereleases below their release", () => {
    expect(compareVersions("0.10.0", "0.9.9")).toBe(1);
    expect(compareVersions("1.0.0", "1.0.0")).toBe(0);
    expect(compareVersions("1.0.0-beta.2", "1.0.0")).toBe(-1);
    expect(compareVersions("1.0.0-beta.10", "1.0.0-beta.2")).toBe(1);
    expect(compareVersions("v1.0.0", "1.0.0")).toBeNull();
  });
});

describe("the feed", () => {
  it("keeps only our desktop tags, skips drafts and prereleases, and sorts newest first", () => {
    const releases = parseFeed([
      release("exp-code-desktop-v0.1.9"),
      release("exp-code-desktop-v0.3.0", { draft: true }),
      release("exp-code-desktop-v0.2.5", { prerelease: true }),
      release("exp-code-desktop-v0.2.1-beta.1"),
      release("exp-code-cli-v9.0.0"),
      release("exp-code-desktop-v0.2.0"),
      { tag_name: 7 }, null,
    ]);
    expect(releases.map((entry) => entry.version)).toEqual(["0.2.0", "0.1.9"]);
    expect(() => parseFeed({ message: "rate limited" })).toThrow();
  });
  it("picks the highest version above the running one that ships this platform's installer", () => {
    const releases = parseFeed([release("exp-code-desktop-v0.2.0"), release("exp-code-desktop-v0.3.0", {}, ["dmg"]), release("exp-code-desktop-v0.1.0")]);
    expect(pickUpdate(releases, "0.1.9", "dmg")?.version).toBe("0.3.0");
    expect(pickUpdate(releases, "0.1.9", "deb")?.version).toBe("0.2.0");
    expect(pickUpdate(releases, "0.3.0", "dmg")).toBeNull();
    expect(pickUpdate(releases, "0.4.0", "dmg")).toBeNull();
  });
});

describe("assets", () => {
  it("chooses the installer for this computer", () => {
    expect(installKindFor("darwin", "arm64", null)).toBe("dmg");
    expect(installKindFor("darwin", "x64", null)).toBeNull();
    expect(installKindFor("linux", "x64", "/home/a/exp-code.AppImage")).toBe("appimage");
    expect(installKindFor("linux", "x64", undefined)).toBe("deb");
    expect(installKindFor("win32", "x64", null)).toBeNull();
    const [parsed] = parseFeed([release("exp-code-desktop-v0.2.0")]);
    expect(assetFor(parsed!, "appimage")?.asset.name).toBe("exp-code-0.2.0-linux-x64.AppImage");
    expect(assetFor(parsed!, "deb")?.checksum.name).toBe("exp-code-0.2.0-linux-x64.deb.sha256");
    expect(assetFor(parsed!, "dmg")?.asset.name).toBe("exp-code-0.2.0-macos-arm64.dmg");
    const [noChecksum] = parseFeed([{ ...release("exp-code-desktop-v0.2.0"), assets: [{ name: "exp-code-0.2.0-macos-arm64.dmg", browser_download_url: "https://x", size: 1 }] }]);
    expect(assetFor(noChecksum!, "dmg")).toBeNull();
  });
});

describe("checksums fail closed", () => {
  let dir = "";
  afterEach(async () => { if (dir) await rm(dir, { recursive: true, force: true }); });
  it("accepts only the exact published hash for the exact asset name", async () => {
    dir = await mkdtemp(join(tmpdir(), "crew-updates-"));
    const file = join(dir, "exp-code-0.2.0-macos-arm64.dmg");
    await writeFile(file, "installer");
    const hex = createHash("sha256").update("installer").digest("hex");
    await expect(verifyFile(file, `${hex}  exp-code-0.2.0-macos-arm64.dmg\n`, "exp-code-0.2.0-macos-arm64.dmg")).resolves.toBeUndefined();
    const problem = (content: string | null, name = "exp-code-0.2.0-macos-arm64.dmg") => verifyFile(file, content, name).then(() => "ok", (error: ChecksumError) => error.problem);
    expect(await problem(null)).toBe("missing");
    expect(await problem("")).toBe("missing");
    expect(await problem("not a checksum")).toBe("malformed");
    expect(await problem(`${hex}  exp-code-0.1.0-macos-arm64.dmg\n`)).toBe("name");
    expect(await problem(`${"0".repeat(64)}  exp-code-0.2.0-macos-arm64.dmg\n`)).toBe("mismatch");
    expect(parseChecksum(`${hex.toUpperCase()}  a.deb`, "a.deb")).toBe(hex);
  });
});

describe("install when idle", () => {
  const base = { enabled: true, ready: true, kind: "appimage" as const, idleSeconds: IDLE_SECONDS, awaySince: 0, activeRuns: 0, now: AWAY_MS };
  it("installs only an AppImage, idle long enough, window away long enough, no bot working", () => {
    expect(idleDecision(base)).toBe("install");
    expect(idleDecision({ ...base, enabled: false })).toBe("never");
    expect(idleDecision({ ...base, ready: false })).toBe("never");
    expect(idleDecision({ ...base, kind: "deb" })).toBe("never");
    expect(idleDecision({ ...base, kind: "dmg" })).toBe("never");
    expect(idleDecision({ ...base, idleSeconds: IDLE_SECONDS - 1 })).toBe("wait");
    expect(idleDecision({ ...base, awaySince: null })).toBe("wait");
    expect(idleDecision({ ...base, now: AWAY_MS - 1 })).toBe("wait");
    expect(idleDecision({ ...base, activeRuns: 1 })).toBe("wait");
  });
});

describe("what's new", () => {
  it("shows after a version change, never on a fresh install or the same version", () => {
    expect(whatsNewDue(null, "0.2.0")).toBe(false);
    expect(whatsNewDue("0.2.0", "0.2.0")).toBe(false);
    expect(whatsNewDue("0.1.9", "0.2.0")).toBe(true);
  });
});
