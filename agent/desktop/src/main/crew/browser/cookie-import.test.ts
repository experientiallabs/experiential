import { createCipheriv, createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { expect, it } from "vitest";
import { chromiumExpiry, cookieKey, decryptValue, importSiteCookies, listSources, type BrowserFamily } from "./cookie-import.js";

const encrypt = (value: string, password: string, host: string) => {
  const cipher = createCipheriv("aes-128-cbc", cookieKey(password), Buffer.alloc(16, 0x20));
  const plain = Buffer.concat([createHash("sha256").update(host).digest(), Buffer.from(value)]);
  return Buffer.concat([Buffer.from("v10"), cipher.update(plain), cipher.final()]);
};
// Chromium's epoch is 1601: microseconds.
const future = BigInt(Math.round((Date.now() / 1000 + 11_644_473_600 + 86_400) * 1e6));

it("copies one site's cookies from a local Chrome profile, decrypted with the keychain key", async () => {
  const root = await mkdtemp(join(tmpdir(), "bb-cookies-"));
  try {
    const family: BrowserFamily = { name: "Google Chrome", folder: join(root, "Chrome"), service: "Chrome Safe Storage", account: "Chrome" };
    await mkdir(join(family.folder, "Default", "Network"), { recursive: true });
    await writeFile(join(family.folder, "Local State"), JSON.stringify({ profile: { info_cache: { Default: { name: "Sam" } } } }));
    const db = new DatabaseSync(join(family.folder, "Default", "Network", "Cookies"));
    db.exec("CREATE TABLE meta (key TEXT, value TEXT); INSERT INTO meta VALUES ('version', '24'); CREATE TABLE cookies (host_key TEXT, name TEXT, value TEXT, encrypted_value BLOB, path TEXT, expires_utc INTEGER, is_secure INTEGER, is_httponly INTEGER, samesite INTEGER);");
    const insert = db.prepare("INSERT INTO cookies VALUES (?, ?, '', ?, '/', ?, 1, 1, ?)");
    insert.run(".github.com", "user_session", encrypt("abc123", "pw", ".github.com"), future, 0);
    insert.run("github.com", "expired", encrypt("old", "pw", "github.com"), 13_000_000_000_000_000n, 1);
    insert.run(".example.org", "other", encrypt("x", "pw", ".example.org"), future, 1);
    db.close();

    expect(await listSources([family])).toEqual([{ id: "0:Default", browser: "Google Chrome", profile: "Sam" }]);
    const cookies = await importSiteCookies("0:Default", "github.com", { families: [family], password: async () => "pw" });
    expect(cookies).toEqual([{ name: "user_session", value: "abc123", domain: ".github.com", path: "/", expires: expect.any(Number), httpOnly: true, secure: true, sameSite: "None" }]);
    await expect(importSiteCookies("0:Default", "google.com", { families: [family], password: async () => "pw" })).rejects.toMatchObject({ reason: "google" });
    await expect(importSiteCookies("0:Default", "nothing.com", { families: [family], password: async () => "pw" })).rejects.toMatchObject({ reason: "nothingFound" });
    await expect(importSiteCookies("3:Default", "github.com", { families: [family], password: async () => "pw" })).rejects.toMatchObject({ reason: "noSource" });
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("reads Chromium's expiry and refuses values it cannot decrypt", () => {
  expect(chromiumExpiry(0)).toBe(-1);
  expect(chromiumExpiry(13_000_000_000_000_000n)).toBe(1_355_526_400);
  expect(() => decryptValue(Buffer.from("v20abcdef"), cookieKey("pw"), false)).toThrow(/cannot read/);
  expect(decryptValue(new Uint8Array(), cookieKey("pw"), false)).toBe("");
});
