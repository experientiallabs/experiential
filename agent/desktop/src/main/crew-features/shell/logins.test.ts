import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { LoginRequests } from "./login-requests.js";
import { LoginVault, loginMatches, siteOf, totpCode, totpKeyOf } from "./logins.js";

const encryption = { available: async () => true, encrypt: async (value: string) => Buffer.from(`sealed:${value}`), decrypt: async (value: Buffer) => value.toString().replace(/^sealed:/, "") };
let root: string | null = null;
afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); root = null; });
const vaultIn = async () => { root = await mkdtemp(join(tmpdir(), "logins-")); return new LoginVault(join(root, "logins.json"), encryption, () => 59_000); };

describe("saved logins", () => {
  it("makes the RFC 6238 code of a base32 key", () => {
    // RFC 6238 appendix B, SHA-1 at 59 seconds: 94287082 (the last six digits).
    expect(totpCode(totpKeyOf("GEZD GNBV GY3T QOJQ GEZD GNBV GY3T QOJQ"), 59_000)).toBe("287082");
    expect(() => totpKeyOf("not a key!")).toThrow("logins.error.totp");
  });

  it("fills on its site but not on a look-alike; an exact host fills only there", () => {
    const login = { host: "app.example.com", exactHost: false, alsoHosts: [] as string[] };
    expect(loginMatches(login, "login.example.com")).toBe(true);
    expect(loginMatches(login, "example.com.evil.net")).toBe(false);
    expect(loginMatches(login, "examplecom.net")).toBe(false);
    expect(loginMatches({ ...login, exactHost: true }, "login.example.com")).toBe(false);
    expect(loginMatches({ ...login, exactHost: true, alsoHosts: ["accounts.example.net"] }, "accounts.example.net")).toBe(true);
    expect(siteOf("shop.example.co.uk")).toBe("example.co.uk");
    expect(loginMatches({ host: "127.0.0.1:4000", exactHost: false, alsoHosts: [] }, "127.0.0.1:5000")).toBe(false);
  });

  it("seals passwords and keys, keeps a password on a change without one, and reads values only for a matching page", async () => {
    const vault = await vaultIn();
    const saved = await vault.save({ site: "https://app.example.com/login", username: "ana@example.com", password: "hunter22", totpKey: "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ" });
    expect(saved).toMatchObject({ host: "app.example.com", username: "ana@example.com", hasTotp: true, source: "added", usedAt: null });
    expect(JSON.stringify(saved)).not.toContain("hunter22");
    expect(await readFile(join(root!, "logins.json"), "utf8")).not.toContain("\"hunter22\"");
    await vault.save({ id: saved.id, exactHost: true });
    expect((await vault.secretsFor(saved.id, "app.example.com")).password).toBe("hunter22");
    await expect(vault.secretsFor(saved.id, "login.example.com")).rejects.toThrow("logins.error.gone");
    expect((await vault.secretsFor(saved.id, "app.example.com")).totp).toBe("287082");
    expect((await vault.list())[0]!.usedAt).toBe(59_000);
    expect((await vault.removeTotp(saved.id)).hasTotp).toBe(false);
    await expect(vault.save({ site: "http://example.com", password: "x" })).rejects.toThrow("logins.error.site");
    await vault.remove(saved.id);
    expect(await vault.list()).toEqual([]);
  });

  it("a request_login card saves the login from the chat and tells the bot only that it was saved", async () => {
    const vault = await vaultIn();
    const changed: string[] = [];
    const requests = new LoginRequests(() => vault, (id) => changed.push(id));
    const plan = { conversationId: "c1", speaker: { name: "Nova" } } as never;
    const answer = requests.tool().run({ site: "https://app.example.com/login", why: "To read the invoices." }, { plan, signal: new AbortController().signal }) as Promise<string>;
    const [request] = requests.list("c1");
    expect(request).toMatchObject({ host: "app.example.com", botName: "Nova", reason: "To read the invoices." });
    await requests.submit(request!.id, { username: "ana", password: "hunter22" });
    const text = await answer;
    expect(text).toContain("Saved. The user saved a login for app.example.com (ana)");
    expect(text).not.toContain("hunter22");
    expect((await vault.list())[0]!.source).toBe("chat");
    expect(requests.list("c1")).toEqual([]);
    expect(changed).toEqual(["c1", "c1"]);
  });
});
