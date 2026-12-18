import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { firefoxExpiry, firefoxProfiles, parseProfilesIni, readFirefoxCookies } from "./cookie-firefox.js";
import { writeFirefoxProfile } from "./cookie.fixture.js";

const later = Math.round(Date.now() / 1000) + 86_400;

it("reads profiles.ini, skipping paths that leave the Firefox folder", () => {
  const text = "[Install1]\nDefault=x\n[Profile0]\nName=Work\nIsRelative=1\nPath=Profiles/abc.work\n[Profile1]\nName=Evil\nIsRelative=1\nPath=../../etc\n[Profile2]\nName=Elsewhere\nIsRelative=0\nPath=/data/ff\n";
  expect(parseProfilesIni(text, "/ff")).toEqual([{ name: "Work", folder: "/ff/Profiles/abc.work" }, { name: "Elsewhere", folder: "/data/ff" }]);
  expect(firefoxExpiry(0)).toBe(-1);
  expect(firefoxExpiry(1_900_000_000)).toBe(1_900_000_000);
  expect(firefoxExpiry(1_900_000_000_000n)).toBe(1_900_000_000);
});

it("copies one site's cookies from a Firefox profile's cookies.sqlite", async () => {
  const root = await mkdtemp(join(tmpdir(), "bb-ff-"));
  try {
    const folder = await writeFirefoxProfile(root, "abc.default-release", [
      { domain: ".github.com", name: "user_session", value: "abc", expires: later, secure: true, httpOnly: true, sameSite: 0 },
      { domain: "github.com", name: "strict", value: "s", expires: later * 1000, sameSite: 2 },
      { domain: "github.com", name: "old", value: "x", expires: 1000 },
      { domain: ".example.org", name: "other", value: "y", expires: later },
    ]);
    expect(await firefoxProfiles(root)).toEqual([{ name: "default-release", folder }]);
    expect(await firefoxProfiles(join(root, "missing"))).toEqual([]);
    expect(await readFirefoxCookies(folder, "github.com")).toEqual([
      { name: "user_session", value: "abc", domain: ".github.com", path: "/", expires: later, httpOnly: true, secure: true, sameSite: "None" },
      { name: "strict", value: "s", domain: "github.com", path: "/", expires: later, httpOnly: false, secure: false, sameSite: "Strict" },
    ]);
    await expect(readFirefoxCookies(join(root, "nope"), "github.com")).rejects.toMatchObject({ reason: "noSource" });
  } finally { await rm(root, { recursive: true, force: true }); }
});
