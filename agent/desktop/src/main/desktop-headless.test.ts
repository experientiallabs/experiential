import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";

// The real safeStorage, as a spy on every method: the headless startup must never call one.
const real = vi.hoisted(() => ({
  isEncryptionAvailable: vi.fn(() => true),
  isAsyncEncryptionAvailable: vi.fn(async () => true),
  getSelectedStorageBackend: vi.fn(() => "keychain"),
  setUsePlainTextEncryption: vi.fn(),
  encryptString: vi.fn(() => Buffer.from("real")),
  decryptString: vi.fn(() => "real"),
  encryptStringAsync: vi.fn(async () => Buffer.from("real")),
  decryptStringAsync: vi.fn(async () => ({ result: "real", shouldReEncrypt: false })),
}));
const switches = vi.hoisted(() => [] as string[][]);

vi.mock("electron", () => {
  class BrowserWindow {}
  class Notification { show() {} }
  const safeStorage = { ...real };
  return {
    app: {
      commandLine: { appendSwitch: (...args: string[]) => { switches.push(args); } },
      setActivationPolicy: vi.fn(), dock: { hide: vi.fn() }, on: vi.fn(), focus: vi.fn(), show: vi.fn(), setLoginItemSettings: vi.fn(),
    },
    BrowserWindow, Notification, safeStorage,
    globalShortcut: { register: vi.fn(), registerAll: vi.fn() },
    shell: { openExternal: vi.fn(), openPath: vi.fn(), showItemInFolder: vi.fn() },
    systemPreferences: { askForMediaAccess: vi.fn() },
  };
});

const processes = process.getBuiltinModule("node:child_process") as unknown as Record<string, unknown>;
const NAMES = ["execFile", "execFileSync", "spawn", "spawnSync", "exec", "execSync"];
const originals = Object.fromEntries(NAMES.map((name) => [name, processes[name]]));
const savedEnv = { ...process.env };

describe("headless startup and the computer's keychain", () => {
  let electron: typeof import("electron");
  beforeAll(async () => {
    process.env.EXP_CODE_DESKTOP_HEADLESS = "1";
    vi.resetModules();
    await import("./desktop-headless.js");
    // The app's own encryption adapter, as index.ts builds it right after.
    electron = await import("electron");
    const { osEncryption } = await import("./os-encryption.js");
    const encryption = osEncryption(electron.safeStorage);
    expect(await encryption.available()).toBe(true);
    expect(await encryption.decrypt(await encryption.encrypt("xpl_secret"))).toBe("xpl_secret");
  });
  afterAll(() => {
    Object.assign(processes, originals);
    process.env = savedEnv;
  });

  it("never calls the real safeStorage, and the replacement keeps secrets readable only in this process", () => {
    for (const spy of Object.values(real)) expect(spy).not.toHaveBeenCalled();
    const sealed = electron.safeStorage.encryptString("token");
    expect(sealed.toString()).not.toContain("token");
    expect(electron.safeStorage.decryptString(sealed)).toBe("token");
  });

  it("turns Chromium's keychain off and marks the process for every other secret store", () => {
    expect(switches).toContainEqual(["use-mock-keychain"]);
    expect(process.env.EXP_CODE_NO_OS_SECRETS).toBe("1");
    expect(process.env.EXP_CODE_CREW_KEYCHAIN).toBe("off");
  });

  it("throws instead of running the keychain tool", () => {
    const run = processes.execFile as (file: string, args: string[]) => unknown;
    expect(() => run("/usr/bin/security", ["find-generic-password", "-w"])).toThrow(/test or headless run/);
    const shell = processes.execSync as (command: string) => unknown;
    expect(() => shell("security find-generic-password -s x")).toThrow(/test or headless run/);
  });

  it("marks every Electron it starts with the mock-keychain switch, and nothing else", async () => {
    const { withMockKeychain } = await import("./desktop-headless.js");
    const flag = "--use-mock-keychain";
    expect(withMockKeychain("spawn", [process.execPath, ["runner.mjs", "run-1"], { env: {} }])).toEqual([process.execPath, ["runner.mjs", "run-1", flag], { env: {} }]);
    expect(withMockKeychain("execFile", [process.execPath, ["-e", "1", flag]])).toEqual([process.execPath, ["-e", "1", flag]]);
    expect(withMockKeychain("fork", ["module.js", { silent: true }])).toEqual(["module.js", [flag], { silent: true }]);
    expect(withMockKeychain("spawn", ["/bin/bash", ["-c", "ls"]])).toEqual(["/bin/bash", ["-c", "ls"]]);
  });
});
