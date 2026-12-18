import { app, BrowserWindow, globalShortcut, Notification, shell, systemPreferences } from "electron";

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
  proto.show = function (this: BrowserWindow) { shown.add(this); };
  proto.showInactive = function (this: BrowserWindow) { shown.add(this); };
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
}
