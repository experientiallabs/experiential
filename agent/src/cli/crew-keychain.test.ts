import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { memoryKeyStore, type MemoryKeyStore } from "../testing/crew-keychain.js";
import { forgetLogin, loginsPath, resolveKey, saveLogin, savedLogin, savedLoginInfo } from "./crew-auth.js";
import { crewKeyStore, KEYCHAIN_SERVICE, keychainAccount, macKeychain, runSecurity, type RunSecurity, type SecurityResult, setCrewKeyStore } from "./crew-keychain.js";

const TOKEN = `ect_abcdefabcdef_${"k".repeat(43)}`;
const login = { id: "abcdefabcdef", name: "my terminal", scope: "control" as const, token: TOKEN, savedAt: "2026-12-18T00:00:00.000Z" };

/** A fake `/usr/bin/security` that records every call and keeps items in memory. */
function fakeSecurity(options: { deny?: boolean } = {}): { run: RunSecurity; calls: { args: string[]; stdin?: string }[]; items: Map<string, string> } {
  const calls: { args: string[]; stdin?: string }[] = [];
  const items = new Map<string, string>();
  const ok = (stdout = ""): SecurityResult => ({ code: 0, stdout, stderr: "" });
  const missing: SecurityResult = { code: 44, stdout: "", stderr: "The specified item could not be found in the keychain." };
  const run: RunSecurity = async (args, opts = {}) => {
    calls.push({ args, stdin: opts.stdin });
    const account = args[args.indexOf("-a") + 1]!;
    switch (args[0]) {
      case "-i": {
        const match = /^add-generic-password -a "([^"]*)" -s (\S+) -l "[^"]*" -T "" -w (\S+)\n$/.exec(opts.stdin ?? "");
        if (match !== null && match[2] === KEYCHAIN_SERVICE) items.set(match[1]!, match[3]!);
        return ok();
      }
      case "delete-generic-password":
        return items.delete(account) ? ok() : missing;
      case "find-generic-password":
        if (!items.has(account)) return missing;
        if (!args.includes("-w")) return ok();
        return options.deny ? { code: 51, stdout: "", stderr: "User canceled the operation." } : ok(`${items.get(account)}\n`);
      default:
        throw new Error(`unexpected security ${args.join(" ")}`);
    }
  };
  return { run, calls, items };
}

describe("macOS keychain store", () => {
  it("saves through security -i so the key is never on argv, trusting no application", async () => {
    const security = fakeSecurity();
    await macKeychain(security.run).save("/p:abc", TOKEN);
    expect(security.items.get("/p:abc")).toBe(TOKEN);
    expect(security.calls.every((call) => !call.args.join(" ").includes(TOKEN))).toBe(true);
    const add = security.calls.find((call) => call.args[0] === "-i")!;
    expect(add.stdin).toContain(' -T "" ');
    expect(add.stdin).not.toContain("-A");
    expect(add.stdin).not.toContain(" -U ");
    // Delete first (updating an item that trusts no app would prompt), verify after (-i exits 0 on failure).
    expect(security.calls.map((call) => call.args[0])).toEqual(["delete-generic-password", "-i", "find-generic-password"]);
    expect(security.calls.at(-1)!.args).not.toContain("-w");
  });

  it("reports a save the keychain did not take", async () => {
    const security = fakeSecurity();
    const broken: RunSecurity = (args, opts) => (args[0] === "-i" ? Promise.resolve({ code: 0, stdout: "", stderr: "" }) : security.run(args, opts));
    await expect(macKeychain(broken).save("/p:abc", TOKEN)).rejects.toThrow("Could not save the Crew key in the login keychain");
  });

  it("refuses to put anything but a key on the command line it writes", async () => {
    await expect(macKeychain(fakeSecurity().run).save("/p:abc", `${TOKEN} -A`)).rejects.toThrow("not a Crew key");
  });

  it("reads with find-generic-password -w, treats exit 44 as no item, and explains a denied prompt", async () => {
    const security = fakeSecurity();
    const store = macKeychain(security.run);
    expect(await store.read("/p:abc")).toBeUndefined();
    await store.save("/p:abc", TOKEN);
    expect(await store.read("/p:abc")).toBe(TOKEN);
    expect(security.calls.at(-1)!.args).toEqual(["find-generic-password", "-a", "/p:abc", "-s", KEYCHAIN_SERVICE, "-w"]);
    const denied = fakeSecurity({ deny: true });
    await macKeychain(denied.run).save("/p:abc", TOKEN);
    await expect(macKeychain(denied.run).read("/p:abc")).rejects.toThrow("click Allow (not Always Allow)");
  });

  it("removes an item, and removing a missing one is not an error", async () => {
    const security = fakeSecurity();
    const store = macKeychain(security.run);
    await store.save("/p:abc", TOKEN);
    await store.remove("/p:abc");
    await store.remove("/p:abc");
    expect(security.items.size).toBe(0);
  });

  it("names the account profile:key id, hashing a profile path it cannot quote", () => {
    expect(keychainAccount("/Users/me/Crew", "abc")).toBe("/Users/me/Crew:abc");
    expect(keychainAccount('/Users/me/"odd"', "abc")).toMatch(/^sha256-[0-9a-f]{16}:abc$/);
  });

  it("is off with EXP_CODE_CREW_KEYCHAIN=off", () => {
    setCrewKeyStore(undefined);
    try {
      expect(crewKeyStore({ EXP_CODE_CREW_KEYCHAIN: "off" })).toBeUndefined();
      expect(crewKeyStore({})?.kind).toBe(process.platform === "darwin" ? "keychain" : undefined);
    } finally {
      setCrewKeyStore(memoryKeyStore());
    }
  });

  it("never uses the keychain in a test or headless run, and refuses to run security there", async () => {
    setCrewKeyStore(undefined);
    try {
      expect(crewKeyStore({ EXP_CODE_DESKTOP_HEADLESS: "1" })).toBeUndefined();
      expect(crewKeyStore({ EXP_CODE_NO_OS_SECRETS: "1" })).toBeUndefined();
    } finally {
      setCrewKeyStore(memoryKeyStore());
    }
    // Unit tests inject a fake; the real tool throws here instead of showing a keychain dialog.
    await expect(runSecurity(["find-generic-password", "-s", "x"])).rejects.toThrow(/test or headless run/);
  });
});

describe("saved logins with a keychain", () => {
  let home: string;
  let env: NodeJS.ProcessEnv;
  let keychain: MemoryKeyStore;
  const profile = "/tmp/crew-profile";
  beforeEach(async () => {
    home = await mkdtemp(join(tmpdir(), "crew-keys-"));
    env = { EXP_CODE_HOME: home };
    keychain = memoryKeyStore();
    setCrewKeyStore(keychain);
  });
  afterEach(async () => {
    setCrewKeyStore(memoryKeyStore());
    await rm(home, { recursive: true, force: true });
  });

  it("never writes the key to the file and reads it back from the keychain", async () => {
    expect(await saveLogin(env, profile, login)).toBe("keychain");
    const text = await readFile(loginsPath(env), "utf8");
    expect(text).not.toContain(TOKEN);
    expect(text).not.toContain("k".repeat(43));
    expect(JSON.parse(text).logins[resolve(profile)]).toEqual({ id: login.id, name: login.name, scope: "control", savedAt: login.savedAt, store: "keychain", account: `${resolve(profile)}:${login.id}` });
    expect((await stat(loginsPath(env))).mode & 0o777).toBe(0o600);
    expect(await savedLoginInfo(env, profile)).not.toHaveProperty("token");
    expect(await savedLogin(env, profile)).toEqual(login);
    expect(await resolveKey(env, profile, undefined)).toEqual({ token: TOKEN, source: "saved" });
  });

  it("replacing a login removes the earlier key's keychain item", async () => {
    await saveLogin(env, profile, login);
    await saveLogin(env, profile, { ...login, id: "111111111111", token: `ect_111111111111_${"z".repeat(43)}` });
    expect([...keychain.items.keys()]).toEqual([`${resolve(profile)}:111111111111`]);
  });

  it("moves a key an older version left in the file into the keychain, once, with a notice", async () => {
    await writeFile(loginsPath(env), JSON.stringify({ version: 1, logins: { [resolve(profile)]: login } }), { mode: 0o600 });
    const notices: string[] = [];
    expect(await savedLogin(env, profile, (line) => notices.push(line))).toEqual(login);
    expect(notices).toEqual([`exp-code crew: moved the saved Crew key from ${loginsPath(env)} into the login keychain.\n`]);
    expect(await readFile(loginsPath(env), "utf8")).not.toContain(TOKEN);
    expect(keychain.items.get(`${resolve(profile)}:${login.id}`)).toBe(TOKEN);
    expect(await savedLogin(env, profile, (line) => notices.push(line))).toEqual(login);
    expect(notices).toHaveLength(1);
  });

  it("says to log in again when the keychain item is gone", async () => {
    await saveLogin(env, profile, login);
    keychain.items.clear();
    await expect(savedLogin(env, profile)).rejects.toThrow("missing from the login keychain");
  });

  it("logout removes the keychain item and the entry", async () => {
    await saveLogin(env, profile, login);
    await forgetLogin(env, profile);
    expect(keychain.items.size).toBe(0);
    expect(await savedLoginInfo(env, profile)).toBeUndefined();
  });

  it("without a keychain (Linux, or EXP_CODE_CREW_KEYCHAIN=off) keeps the key in the owner-only file", async () => {
    setCrewKeyStore(null);
    expect(await saveLogin(env, profile, login)).toBe("file");
    expect(JSON.parse(await readFile(loginsPath(env), "utf8")).logins[resolve(profile)].token).toBe(TOKEN);
    expect((await stat(loginsPath(env))).mode & 0o777).toBe(0o600);
    expect(await savedLogin(env, profile)).toEqual(login);
  });
});
