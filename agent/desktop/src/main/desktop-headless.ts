import { app, BrowserWindow, globalShortcut, Notification, safeStorage, shell, systemPreferences } from "electron";
import { createCipheriv, createDecipheriv, randomBytes } from "node:crypto";
import { OsSecretsRefused } from "../../../src/auth/os-secrets.js";
import { directoryConnector } from "../connector-directory.js";

/**
 * `EXP_CODE_DESKTOP_HEADLESS=1`: the app runs for tests and screenshot scripts without ever
 * appearing or taking focus on the computer it runs on. Windows are created, laid out and painted
 * off screen (page screenshots and `capturePage` still work), but never shown or focused; on macOS
 * the app has no Dock icon and never becomes the active app. Nothing leaves the app: no system
 * notifications, tray item, global shortcut, login item, browser or Finder window, or permission
 * prompt. Tests that need one of those stub it themselves with `app.evaluate`.
 */
export const headless = process.env.EXP_CODE_DESKTOP_HEADLESS === "1";

/** What a headless run would have opened outside the app (`shell.openExternal` and friends), for tests to read. */
export const headlessRecord: { kind: string; target: string }[] = [];

if (headless) {
  // Never the computer's keychain. Chromium's own key store (cookies, and safeStorage underneath)
  // is a mock keychain, and safeStorage itself is replaced, before any feature module loads, by an
  // in-memory cipher with a key that dies with the process: every secret store (os-encryption.ts)
  // works without the OS. Tests that bring saved ciphertext swap in their own key the same way
  // (tests/credentials.ts installTestEncryption). The real methods are unreachable from here on.
  process.env.EXP_CODE_NO_OS_SECRETS = "1";
  process.env.EXP_CODE_CREW_KEYCHAIN = "off";
  app.commandLine.appendSwitch("use-mock-keychain");
  if (process.platform === "linux") app.commandLine.appendSwitch("password-store", "basic");
  installMemoryCipher(safeStorage as unknown as Record<string, unknown>);
  // And no process of ours asks the keychain directly: running `security` throws instead of prompting.
  const processes = process.getBuiltinModule("node:child_process") as unknown as Record<string, unknown>;
  const keychainTool = (file: unknown, args: unknown) => {
    const words = [String(file), ...(Array.isArray(args) ? args.map(String) : [])].join(" ");
    return /(^|[\s/])security(\s|$)/.test(String(file)) || /^\s*(\/usr\/bin\/)?security\s/.test(words);
  };
  for (const name of ["execFile", "execFileSync", "spawn", "spawnSync", "exec", "execSync", "fork"]) {
    const original = processes[name] as (...args: unknown[]) => unknown;
    processes[name] = function (this: unknown, ...args: unknown[]) {
      if (name !== "fork" && keychainTool(args[0], args[1])) throw new OsSecretsRefused(`run ${String(args[0])}`);
      return original.apply(this, withMockKeychain(name, args));
    };
  }
  // Before any window exists: an accessory app has no Dock icon and is never brought to the front.
  if (process.platform === "darwin") {
    app.setActivationPolicy("accessory");
    app.dock?.hide();
  }
  const noop = function (this: unknown) { return undefined; };
  const proto = BrowserWindow.prototype as unknown as Record<string, unknown>;
  for (const name of ["focus", "moveTop", "setAlwaysOnTop", "maximize", "setFullScreen", "flashFrame"]) proto[name] = noop;
  // show() only records that the window would be visible, so code and tests that ask isVisible() still follow the app's logic.
  const shown = new WeakSet<object>();
  const hide = proto.hide as (this: BrowserWindow) => void;
  // On Linux (an X server such as xvfb) a window that is never mapped draws no frames, so page
  // screenshots would wait forever: there the window is mapped, without focus, far off every display.
  const showInactive = proto.showInactive as (this: BrowserWindow) => void;
  // Wayland ignores window positions, so a Wayland session keeps the window unmapped (no screenshots there).
  const map = (window: BrowserWindow) => { if (process.platform === "linux" && !process.env.WAYLAND_DISPLAY) showInactive.call(window); };
  proto.show = function (this: BrowserWindow) { shown.add(this); map(this); };
  proto.showInactive = function (this: BrowserWindow) { shown.add(this); map(this); };
  proto.hide = function (this: BrowserWindow) { shown.delete(this); hide.call(this); };
  proto.isVisible = function (this: BrowserWindow) { return shown.has(this); };
  app.on("browser-window-created", (_event, window) => {
    window.setSkipTaskbar(true);
    window.setFocusable(false);
    // Far outside every display, so even a window something forces visible is never on screen.
    window.setPosition(-20000, -20000);
  });
  const appMethods = app as unknown as Record<string, unknown>;
  appMethods.focus = noop;
  appMethods.show = noop;
  appMethods.setLoginItemSettings = noop;
  if (app.dock) Object.assign(app.dock, { show: async () => {}, bounce: () => 0 });
  // A system notification would surface on screen; the shell's in-app record mode keeps them.
  process.env.EXP_CODE_DESKTOP_NOTIFICATIONS = "record";
  (Notification.prototype as unknown as Record<string, unknown>).show = noop;
  const shortcuts = globalShortcut as unknown as Record<string, unknown>;
  shortcuts.register = () => true;
  shortcuts.registerAll = noop;
  const record = (kind: string) => async (target: string) => { headlessRecord.push({ kind, target: String(target) }); return ""; };
  const shellMethods = shell as unknown as Record<string, unknown>;
  shellMethods.openExternal = record("openExternal");
  shellMethods.openPath = record("openPath");
  shellMethods.showItemInFolder = (target: string) => { headlessRecord.push({ kind: "showItemInFolder", target: String(target) }); };
  if (process.platform === "darwin") (systemPreferences as unknown as Record<string, unknown>).askForMediaAccess = async () => false;
  pointDirectoryAt(process.env.EXP_CODE_DESKTOP_TEST_DIRECTORY);
}

/**
 * Headless runs only: `EXP_CODE_DESKTOP_TEST_DIRECTORY` (`{"notion": "http://127.0.0.1:1234/mcp"}`)
 * points directory connectors at local fake servers, so tests walk a real sign-in without the vendor.
 */
export function pointDirectoryAt(json: string | undefined): void {
  if (!json) return;
  for (const [id, url] of Object.entries(JSON.parse(json) as Record<string, string>)) {
    const entry = directoryConnector(id);
    if (entry && /^http:\/\/127\.0\.0\.1:\d+\//.test(url)) (entry as { url: string }).url = url;
  }
}

/** Replaces Electron's safeStorage with AES-256-GCM under a per-process random key (headless and tests only). */
export function installMemoryCipher(storage: Record<string, unknown>): void {
  const key = randomBytes(32);
  const encrypt = (value: string): Buffer => {
    const nonce = randomBytes(12);
    const cipher = createCipheriv("aes-256-gcm", key, nonce);
    const body = Buffer.concat([cipher.update(value, "utf8"), cipher.final()]);
    return Buffer.concat([nonce, cipher.getAuthTag(), body]);
  };
  const decrypt = (value: Buffer): string => {
    const cipher = createDecipheriv("aes-256-gcm", key, value.subarray(0, 12));
    cipher.setAuthTag(value.subarray(12, 28));
    return Buffer.concat([cipher.update(value.subarray(28)), cipher.final()]).toString("utf8");
  };
  Object.assign(storage, {
    isEncryptionAvailable: () => true,
    isAsyncEncryptionAvailable: async () => true,
    getSelectedStorageBackend: () => "gnome_libsecret",
    setUsePlainTextEncryption: () => { throw new OsSecretsRefused("switch safeStorage to plain text"); },
    encryptString: encrypt,
    decryptString: decrypt,
    encryptStringAsync: async (value: string) => encrypt(value),
    decryptStringAsync: async (value: Buffer) => ({ result: decrypt(value), shouldReEncrypt: false }),
  });
}

/**
 * Every Electron this headless app starts (its runners and installers run the same binary in Node
 * mode, and fork() too) carries Chromium's mock-keychain switch after its script, like the app
 * itself: whatever that process loads, it never reaches the computer's keychain. The runner entry
 * drops the switch from its arguments.
 */
export function withMockKeychain(name: string, args: unknown[]): unknown[] {
  const ours = name === "fork" || args[0] === process.execPath;
  if (!ours || name === "exec" || name === "execSync") return args;
  const position = 1;
  const given = Array.isArray(args[position]) ? (args[position] as unknown[]).map(String) : null;
  if (given?.includes("--use-mock-keychain")) return args;
  const next = [...args];
  if (given) next[position] = [...given, "--use-mock-keychain"];
  else next.splice(position, 0, ["--use-mock-keychain"]);
  return next;
}
