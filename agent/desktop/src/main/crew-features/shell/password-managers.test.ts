import { chmod, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { checkedSource, fieldOf, PasswordManagers, SESSION_TTL_MS } from "./password-managers.js";
import { SecretVault } from "./vault.js";

const BOT = "11111111-1111-4111-8111-111111111111";
const encryption = {
  available: async () => true,
  encrypt: async (value: string) => Buffer.from(`sealed:${Buffer.from(value).toString("hex")}`),
  decrypt: async (sealed: Buffer) => Buffer.from(sealed.toString().replace(/^sealed:/, ""), "hex").toString(),
};

let root = "";
let bin = "";
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "crew-pm-")); bin = join(root, "bin"); await mkdir(bin); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

async function tool(name: string, body: string, mode = 0o755) {
  await writeFile(join(bin, name), `#!/bin/sh\n${body}\n`);
  await chmod(join(bin, name), mode);
}
const managers = (extra: Partial<ConstructorParameters<typeof PasswordManagers>[0]> = {}) =>
  new PasswordManagers({ dirs: [bin], env: { PATH: "/usr/bin:/bin", HOME: root }, ...extra });

/** A fake 1Password CLI: signed in, reads one reference, and records the environment it got. */
const OP = `case "$1" in
  --version) echo 2.30.0 ;;
  whoami) echo "URL: example" ;;
  read) env > "${"$"}{HOME}/op-env"; if [ "$2" = "op://Work/GitHub/token" ]; then echo "ghp_from_onepassword"; else echo "[ERROR] could not find item" >&2; exit 1; fi ;;
  *) exit 2 ;;
esac`;
/** A fake Bitwarden CLI: master password "hunter2" gives session "sess123". */
const BW = `case "$1" in
  --version) echo 2024.9.0 ;;
  status) if [ "$BW_SESSION" = "sess123" ]; then echo '{"status":"unlocked"}'; else echo '{"status":"locked"}'; fi ;;
  unlock) if [ "$EXP_BW_PASSWORD" = "hunter2" ]; then printf sess123; else echo "Invalid master password." >&2; exit 1; fi ;;
  get) [ "$BW_SESSION" = "sess123" ] || { echo "Vault is locked." >&2; exit 1; }
    case "$2" in
      password) echo "bw_password_value" ;;
      item) echo '{"login":{"username":"ada","password":"bw_password_value"},"fields":[{"name":"api key","value":"bw_custom"}]}' ;;
    esac ;;
  *) exit 2 ;;
esac`;

describe("detection fails closed", () => {
  it("reports a missing tool as missing", async () => {
    expect((await managers().status()).map((entry) => entry.state)).toEqual(["missing", "missing"]);
  });
  it("treats a file that is not executable as missing", async () => {
    await tool("op", OP, 0o644);
    expect((await managers().status())[0]).toEqual({ id: "op", state: "missing", version: null, unlockedUntil: null });
  });
  it("treats a tool that prints no version as missing", async () => {
    await tool("op", `echo "hello there"`);
    await tool("bw", `exit 3`);
    expect((await managers().status()).map((entry) => entry.state)).toEqual(["missing", "missing"]);
  });
  it("treats a tool that hangs on --version as missing", async () => {
    await tool("op", `sleep 5`);
    const started = Date.now();
    expect((await managers({ versionTimeoutMs: 300 }).status())[0]!.state).toBe("missing");
    expect(Date.now() - started).toBeLessThan(3000);
  });
  it("never passes a broken tool over for another one later in the search", async () => {
    const other = join(root, "other");
    await mkdir(other);
    await tool("op", `echo nope`);
    await writeFile(join(other, "op"), `#!/bin/sh\n${OP}\n`); await chmod(join(other, "op"), 0o755);
    expect((await managers({ dirs: [bin, other] }).status())[0]!.state).toBe("missing");
  });

});

describe("1Password", () => {
  it("is ready when signed in, and signed out when whoami fails", async () => {
    await tool("op", OP);
    expect((await managers().status())[0]).toEqual({ id: "op", state: "ready", version: "2.30.0", unlockedUntil: null });
    await tool("op", `[ "$1" = --version ] && echo 2.30.0 && exit 0; exit 1`);
    expect((await managers().status())[0]!.state).toBe("signedOut");
  });
  it("reads a reference with a minimal environment and strips the trailing newline", async () => {
    await tool("op", OP);
    const pm = new PasswordManagers({ dirs: [bin], env: { PATH: "/usr/bin:/bin", HOME: root, AWS_SECRET: "leak" } });
    expect(await pm.read("GITHUB_TOKEN", { kind: "1password", ref: "op://Work/GitHub/token" })).toBe("ghp_from_onepassword");
    const env = await readFile(join(root, "op-env"), "utf8");
    expect(env).not.toContain("AWS_SECRET");
    expect(env).toContain(`HOME=${root}`);
  });
  it("names the secret, not a value, when a read fails", async () => {
    await tool("op", OP);
    await expect(managers().read("GITHUB_TOKEN", { kind: "1password", ref: "op://Work/Missing/token" })).rejects.toThrow("Could not read the secret GITHUB_TOKEN from 1Password: [ERROR] could not find item");
  });
  it("stops a read that takes too long", async () => {
    await tool("op", `[ "$1" = --version ] && echo 2.30.0 && exit 0; sleep 5`);
    await expect(managers({ readTimeoutMs: 300 }).read("X", { kind: "1password", ref: "op://a/b/c" })).rejects.toThrow(/did not answer/);
  });
});

describe("Bitwarden", () => {
  it("is locked until unlocked, then reads, then forgets the session", async () => {
    await tool("bw", BW);
    let now = 1_000;
    const pm = managers({ now: () => now });
    expect((await pm.status())[1]!.state).toBe("locked");
    await expect(pm.read("DB", { kind: "bitwarden", item: "db", field: "password" })).rejects.toThrow("Could not read the secret DB from Bitwarden: Bitwarden is locked.");
    await expect(pm.unlockBitwarden("wrong")).rejects.toThrow(/did not unlock/);
    expect(await pm.unlockBitwarden("hunter2")).toEqual({ id: "bw", state: "ready", version: "2024.9.0", unlockedUntil: 1_000 + SESSION_TTL_MS });
    expect(await pm.read("DB", { kind: "bitwarden", item: "db", field: "password" })).toBe("bw_password_value");
    expect(await pm.read("USER", { kind: "bitwarden", item: "db", field: "username" })).toBe("ada");
    expect(await pm.read("KEY", { kind: "bitwarden", item: "db", field: "api key" })).toBe("bw_custom");
    await expect(pm.read("NOPE", { kind: "bitwarden", item: "db", field: "pin" })).rejects.toThrow(/no field named pin/);
    now += SESSION_TTL_MS;
    expect((await pm.status())[1]!.state).toBe("locked");
    await pm.unlockBitwarden("hunter2");
    pm.lockBitwarden();
    expect((await pm.status())[1]!.state).toBe("locked");
  });
  it("reports signed out from the status JSON", async () => {
    await tool("bw", `[ "$1" = --version ] && echo 2024.9.0 && exit 0; echo '{"status":"unauthenticated"}'`);
    expect((await managers().status())[1]!.state).toBe("signedOut");
  });
});

describe("sources", () => {
  it("checks references", () => {
    expect(checkedSource({ kind: "1password", ref: " op://Work/GitHub/token " })).toEqual({ kind: "1password", ref: "op://Work/GitHub/token" });
    expect(checkedSource({ kind: "1password", ref: "op://Work/Item/Section/field?attribute=otp" })).toMatchObject({ kind: "1password" });
    expect(() => checkedSource({ kind: "1password", ref: "op://Work" })).toThrow(/op:\/\//);
    expect(() => checkedSource({ kind: "bitwarden", item: "--session=x", field: "password" })).toThrow();
    expect(checkedSource({ kind: "bitwarden", item: "GitHub", field: "" })).toEqual({ kind: "bitwarden", item: "GitHub", field: "password" });
    expect(() => checkedSource({ kind: "cloud" })).toThrow();
    expect(fieldOf("not json", "password")).toBeNull();
  });
});

describe("vault with password managers", () => {
  it("stores a reference without a value, reads it at use, and keeps old files loading", async () => {
    await tool("op", OP);
    const path = join(root, "vault.json");
    // A vault written before sources existed.
    await writeFile(path, JSON.stringify({ version: 1, entries: [{ name: "OLD", description: "", bots: "all", updatedAt: 1, uses: 0, usedAt: null, sealed: (await encryption.encrypt("old_value_123")).toString("base64") }] }));
    const vault = new SecretVault(path, encryption, managers());
    expect(await vault.list()).toEqual([expect.objectContaining({ name: "OLD", source: { kind: "stored" } })]);
    await vault.save({ name: "GITHUB_TOKEN", bots: [BOT], source: { kind: "1password", ref: "op://Work/GitHub/token" } });
    await expect(vault.save({ name: "BAD", source: { kind: "1password", ref: "op://Work/GitHub/token" }, value: "x" })).rejects.toThrow(/no value here/);
    expect(await vault.valuesFor(BOT, ["GITHUB_TOKEN", "OLD"])).toEqual([{ name: "GITHUB_TOKEN", value: "ghp_from_onepassword" }, { name: "OLD", value: "old_value_123" }]);
    const file = await readFile(path, "utf8");
    expect(file).not.toContain("ghp_from_onepassword");
    expect(file).toContain("op://Work/GitHub/token");
    const reopened = new SecretVault(path, encryption, managers());
    expect((await reopened.list()).find((entry) => entry.name === "GITHUB_TOKEN")).toMatchObject({ source: { kind: "1password", ref: "op://Work/GitHub/token" }, uses: 1 });
    // Switching back to stored needs a value.
    await expect(reopened.save({ name: "GITHUB_TOKEN", source: { kind: "stored" } })).rejects.toThrow(/Enter the secret's value/);
    await reopened.save({ name: "GITHUB_TOKEN", source: { kind: "stored" }, value: "now_stored_here" });
    expect(await reopened.valuesFor(BOT, ["GITHUB_TOKEN"])).toEqual([{ name: "GITHUB_TOKEN", value: "now_stored_here" }]);
  });
  it("fails the use, without counting it, when a manager read fails", async () => {
    const vault = new SecretVault(join(root, "vault.json"), encryption, managers());
    await vault.save({ name: "DB", source: { kind: "bitwarden", item: "db", field: "password" } });
    await expect(vault.valuesFor(BOT, ["DB"])).rejects.toThrow("Could not read the secret DB from Bitwarden: the Bitwarden CLI is not installed on this computer.");
    expect((await vault.list())[0]!.uses).toBe(0);
  });
});
