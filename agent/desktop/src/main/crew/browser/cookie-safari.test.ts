import { chmod, mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { binaryCookies } from "./cookie.fixture.js";
import { FULL_DISK_ACCESS, parseBinaryCookies, readSafariCookies, safariCookieFile, safariCookieFiles } from "./cookie-safari.js";

const later = Math.round(Date.now() / 1000) + 86_400;
const cookies = [
  { domain: ".github.com", name: "user_session", value: "abc", expires: later, secure: true, httpOnly: true },
  { domain: "github.com", name: "plain", value: "p", path: "/app", expires: later },
  { domain: "github.com", name: "old", value: "x", expires: 1_000_000_000 },
  { domain: ".example.org", name: "other", value: "y", expires: later },
];

it("parses Safari's binary cookie format", () => {
  const parsed = parseBinaryCookies(binaryCookies(cookies));
  expect(parsed).toHaveLength(4);
  expect(parsed[0]).toEqual({ domain: ".github.com", name: "user_session", path: "/", value: "abc", expires: later, secure: true, httpOnly: true });
  expect(parsed[1]).toMatchObject({ path: "/app", secure: false, httpOnly: false });
  expect(() => parseBinaryCookies(Buffer.from("nope"))).toThrow(/cannot read/);
  const broken = binaryCookies(cookies);
  broken.writeUInt32BE(9_999, 8);
  expect(() => parseBinaryCookies(broken)).toThrow(/cannot read/);
});

it("reads one site's unexpired cookies, and names the Full Disk Access fix when macOS refuses", async () => {
  const root = await mkdtemp(join(tmpdir(), "bb-safari-"));
  try {
    const [container, legacy] = safariCookieFiles(root) as [string, string];
    expect(await safariCookieFile([container, legacy])).toBeNull();
    await mkdir(join(legacy, ".."), { recursive: true });
    await writeFile(legacy, binaryCookies(cookies));
    expect(await safariCookieFile([container, legacy])).toEqual({ path: legacy, access: "found" });
    expect(await readSafariCookies(legacy, "github.com")).toEqual([
      { name: "user_session", value: "abc", domain: ".github.com", path: "/", expires: later, httpOnly: true, secure: true, sameSite: "Lax" },
      { name: "plain", value: "p", domain: "github.com", path: "/app", expires: later, httpOnly: false, secure: false, sameSite: "Lax" },
    ]);
    // An unreadable file reads like macOS's privacy refusal (EACCES here, EPERM under Full Disk Access).
    if (process.getuid?.() !== 0) {
      await chmod(legacy, 0o000);
      expect(await safariCookieFile([legacy])).toEqual({ path: legacy, access: "denied" });
      await expect(readSafariCookies(legacy, "github.com")).rejects.toMatchObject({ reason: "permission", message: FULL_DISK_ACCESS });
      await chmod(legacy, 0o600);
    }
  } finally { await rm(root, { recursive: true, force: true }); }
});
