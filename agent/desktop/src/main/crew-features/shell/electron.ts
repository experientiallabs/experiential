import { app, clipboard, dialog, Menu, nativeImage, Notification, powerMonitor, powerSaveBlocker, shell, Tray, type BrowserWindow, type MenuItemConstructorOptions } from "electron";
import { mkdir, rm, writeFile } from "node:fs/promises";
import { homedir, userInfo } from "node:os";
import { join } from "node:path";
import type { DesktopEvent } from "../../../shared.js";
import type { CredentialEncryption } from "../../credentials.js";
import type { DesktopService } from "../../service.js";
import { CREW_SCHEME, isCrewLink } from "./deep-links.js";
import { runningShell } from "./index.js";
import { attachShellPlatform, type ShellPlatform } from "./platform.js";
import { headless } from "../../desktop-headless.js";

/** The launch argument a login item passes, so Crew starts in the tray without a window. */
export const HIDDEN_ARG = "--hidden";
/** Links that arrived before the shell started (macOS sends them before `ready`). */
const early: string[] = [];
let quitting = false;

/** Whether this launch should keep its window hidden: a login launch, or `--hidden`. */
export function launchedHidden(argv: readonly string[]): boolean {
  if (argv.includes(HIDDEN_ARG)) return true;
  try { return process.platform === "darwin" && app.getLoginItemSettings().wasOpenedAtLogin === true; } catch { return false; }
}
/** Whether this process was started to open a Crew link (it then opens Crew, not the classic app). */
export function crewLinkIn(argv: readonly string[]): string | undefined {
  return argv.find((value) => isCrewLink(value));
}

/** Call at startup, before `ready`, in the Crew variant: catches links the system hands over early. */
export function listenForCrewLinks(): void {
  app.on("open-url", (event, url) => {
    event.preventDefault();
    const shellNow = runningShell();
    if (shellNow) shellNow.openLink(url); else early.push(url);
  });
  app.on("before-quit", () => { quitting = true; });
  const link = crewLinkIn(process.argv);
  if (link) early.push(link);
}

/** The asset folder beside main.cjs. */
const assets = () => join(__dirname, "branding");

export interface CrewShellWiring {
  /** Every app event, before it goes to the window. */
  observe(event: DesktopEvent): void;
  /** The window was made: close-to-tray applies to it. */
  window(window: BrowserWindow): void;
  /** A second launch: forward its link; true when it must not show the window (a hidden login launch). */
  secondInstance(argv: readonly string[]): boolean;
}

/** Attaches Crew's shell to Electron. Call in the Crew variant after `ready` and before the Crew features start. */
export function attachCrewShell(options: { window: () => BrowserWindow | null; service: DesktopService; encryption: CredentialEncryption; emit: (event: DesktopEvent) => void }): CrewShellWiring {
  const { service } = options;
  const record = process.env.EXP_CODE_DESKTOP_NOTIFICATIONS === "record";
  /** Banners raised in record mode, for end-to-end tests: nothing reaches the system. */
  const recorded: Array<{ title: string; body: string; click(): void; closed: boolean }> = [];
  if (record) (globalThis as Record<string, unknown>).__crewBanners = recorded;
  let tray: Tray | null = null;
  let trayAct: (action: Parameters<Parameters<ShellPlatform["setTray"]>[1]>[0]) => void = () => {};
  let blocker: number | null = null;
  let closeToTray = false;
  const powerListeners: Array<() => void> = [];
  const focusListeners: Array<() => void> = [];
  powerMonitor.on("on-battery", () => powerListeners.forEach((listener) => listener()));
  powerMonitor.on("on-ac", () => powerListeners.forEach((listener) => listener()));
  const showWindow = () => {
    const window = options.window();
    if (!window || window.isDestroyed()) return;
    if (window.isMinimized()) window.restore();
    window.show();
    window.focus();
  };
  const loginSupported = () => app.isPackaged && (process.platform === "darwin" || process.platform === "linux");
  const linuxAutostart = join(process.env.XDG_CONFIG_HOME || join(homedir(), ".config"), "autostart", "exp-code-crew.desktop");

  const platform: ShellPlatform = {
    showNotification: (banner, onClick) => {
      if (record) {
        const entry = { ...banner, click: onClick, closed: false };
        recorded.push(entry);
        return { close: () => { entry.closed = true; } };
      }
      if (!Notification.isSupported()) return null;
      const notification = new Notification({ title: banner.title, body: banner.body, silent: banner.silent, icon: join(assets(), "experiential.png") });
      notification.on("click", onClick);
      notification.show();
      return { close: () => notification.close() };
    },
    testNotification: async (banner) => {
      // Record mode answers at once; EXP_CODE_DESKTOP_NOTIFICATIONS_TEST=failed plays a system refusal.
      if (record) {
        recorded.push({ ...banner, click: () => {}, closed: false });
        return process.env.EXP_CODE_DESKTOP_NOTIFICATIONS_TEST === "failed"
          ? { shown: false, reason: "failed", error: "Notifications are turned off for this app in System Settings." } : { shown: true };
      }
      if (!Notification.isSupported()) return { shown: false, reason: "unsupported" };
      return new Promise((resolve) => {
        const notification = new Notification({ title: banner.title, body: banner.body, silent: banner.silent, icon: join(assets(), "experiential.png") });
        const timer = setTimeout(() => resolve({ shown: false, reason: "timeout" }), 8_000);
        notification.on("show", () => { clearTimeout(timer); resolve({ shown: true }); });
        notification.on("failed", (_event, error) => { clearTimeout(timer); resolve({ shown: false, reason: "failed", error: String(error).slice(0, 300) }); });
        notification.on("click", showWindow);
        notification.show();
      });
    },
    setBadge: (count) => { app.setBadgeCount(Math.max(0, Math.min(count, 999))); },
    setTray: (menu, act) => {
      trayAct = act;
      closeToTray = !!menu && (runningShell()?.settings.startup.closeToTray ?? false);
      // A headless run (tests, screenshots) puts nothing in the menu bar.
      if (!menu || headless) { tray?.destroy(); tray = null; return; }
      if (!tray) {
        const image = process.platform === "darwin" ? nativeImage.createFromPath(join(assets(), "trayTemplate.png")) : nativeImage.createFromPath(join(assets(), "experiential.png")).resize({ width: 22, height: 22 });
        if (process.platform === "darwin") image.setTemplateImage(true);
        tray = new Tray(image);
        tray.on("click", () => { if (process.platform !== "darwin") showWindow(); });
      }
      tray.setToolTip(menu.tooltip);
      if (process.platform === "darwin") tray.setTitle(menu.attention ? "•" : "");
      const template: MenuItemConstructorOptions[] = menu.items.map((item) => item.type === "separator" ? { type: "separator" }
        : { type: item.type, label: item.label, enabled: item.enabled ?? true, checked: item.checked, click: item.action ? () => trayAct(item.action!) : undefined });
      tray.setContextMenu(Menu.buildFromTemplate(template));
    },
    loginSupported,
    setOpenAtLogin: (open) => {
      if (!loginSupported()) return;
      if (process.platform === "darwin") { app.setLoginItemSettings({ openAtLogin: open, args: [HIDDEN_ARG] }); return; }
      const entry = `[Desktop Entry]\nType=Application\nName=Exp Desktop Crew\nExec="${process.execPath}" ${HIDDEN_ARG}\nX-GNOME-Autostart-enabled=true\n`;
      void (open ? mkdir(join(linuxAutostart, ".."), { recursive: true }).then(() => writeFile(linuxAutostart, entry, { mode: 0o644 })) : rm(linuxAutostart, { force: true }))
        .catch((error: Error) => options.emit({ type: "error", message: `Open at login: ${error.message}` }));
    },
    keepAwake: (on) => {
      if (on && blocker === null) blocker = powerSaveBlocker.start("prevent-app-suspension");
      else if (!on && blocker !== null) { powerSaveBlocker.stop(blocker); blocker = null; }
    },
    onBattery: () => powerMonitor.isOnBatteryPower(),
    onPowerChange: (listener) => { powerListeners.push(listener); },
    showWindow,
    windowFocused: () => { const window = options.window(); return !!window && !window.isDestroyed() && window.isVisible() && window.isFocused(); },
    onWindowFocus: (listener) => { focusListeners.push(listener); },
    stop: (id, graceMs) => service.stop(id, graceMs),
    working: () => { const slots = service.slots(); return [...slots.active.map((run) => run.conversationId), ...slots.queued.flatMap((entry) => entry.conversationId ?? [])]; },
    slots: () => { const slots = service.slots(); return { active: slots.active.length, queued: slots.queued.length, limit: slots.limit }; },
    workingDirectory: (id) => service.store.workingDirectory(id),
    approvals: () => service.approvals.list(),
    encryption: options.encryption,
    chooseSavePath: async (name, filters) => {
      const window = options.window();
      const result = window ? await dialog.showSaveDialog(window, { defaultPath: join(app.getPath("downloads"), name), filters }) : await dialog.showSaveDialog({ defaultPath: join(app.getPath("downloads"), name), filters });
      return result.canceled || !result.filePath ? null : result.filePath;
    },
    chooseOpenPath: async (filters) => {
      const window = options.window();
      const settings = { properties: ["openFile" as const, "showHiddenFiles" as const], filters: [...filters, { name: "All files", extensions: ["*"] }] };
      const result = window ? await dialog.showOpenDialog(window, settings) : await dialog.showOpenDialog(settings);
      return result.canceled ? null : result.filePaths[0] ?? null;
    },
    openPath: async (path) => { await mkdir(path, { recursive: true, mode: 0o700 }); const problem = await shell.openPath(path); if (problem) throw new Error(problem); },
    revealPath: (path) => shell.showItemInFolder(path),
    openSystemNotificationSettings: async () => {
      if (process.platform === "darwin") await shell.openExternal("x-apple.systempreferences:com.apple.Notifications-Settings.extension");
      else throw new Error("Open your desktop's notification settings to allow Exp Desktop Crew.");
    },
    copy: (text) => clipboard.writeText(text),
    about: () => ({ version: app.getVersion(), electron: process.versions.electron, chrome: process.versions.chrome, node: process.versions.node, platform: `${process.platform} ${process.arch}` }),
    systemLocale: () => app.getPreferredSystemLanguages()[0] ?? app.getLocale(),
    systemUserName: () => { try { const name = userInfo().username; return name.charAt(0).toUpperCase() + name.slice(1); } catch { return ""; } },
    emit: options.emit,
    quit: () => app.quit(),
    onboardingOff: process.env.EXP_CODE_DESKTOP_ONBOARDING === "off",
  };
  attachShellPlatform(platform);
  if (app.isPackaged && !app.isDefaultProtocolClient(CREW_SCHEME)) app.setAsDefaultProtocolClient(CREW_SCHEME);
  app.on("activate", showWindow);
  return {
    observe: (event) => runningShell()?.observe(event),
    window: (window) => {
      window.on("focus", () => focusListeners.forEach((listener) => listener()));
      window.on("close", (event) => {
        if (quitting || !closeToTray || !tray) return;
        event.preventDefault();
        window.hide();
      });
      // Links that arrived before the shell started.
      const pending = early.splice(0);
      const shellNow = runningShell();
      for (const url of pending) shellNow?.openLink(url);
    },
    secondInstance: (argv) => {
      const link = crewLinkIn(argv);
      if (link) { runningShell()?.openLink(link); return true; }
      return argv.includes(HIDDEN_ARG);
    },
  };
}
