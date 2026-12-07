import { app, BrowserWindow, WebContentsView, clipboard, dialog, ipcMain, Menu, protocol, safeStorage, session, shell, type IpcMainInvokeEvent } from "electron";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { DesktopEvent, PlatformAccount } from "../shared.js";
import { PlatformAccountSession } from "./platform-account.js";
import { PlatformView } from "./platform-view.js";
import { DesktopCredentials } from "./credentials.js";
import { DesktopService } from "./service.js";
import { ConversationStore, workspaceFile } from "./storage.js";

const ORIGIN = "exp-code://app";
protocol.registerSchemesAsPrivileged([{ scheme: "exp-code", privileges: { standard: true, secure: true, supportFetchAPI: true } }]);
app.setName("EXP Code");
if (process.env.EXP_CODE_DESKTOP_DATA) app.setPath("userData", process.env.EXP_CODE_DESKTOP_DATA);
const ownsLock = app.requestSingleInstanceLock();
if (!ownsLock) app.quit();
let window: BrowserWindow | null = null;
let chat: WebContentsView | undefined;
let service: DesktopService;
let accounts: PlatformAccountSession;
let platform: PlatformView | undefined;
let accountAction = false;
let quitting = false;

function trusted(event: IpcMainInvokeEvent): void {
  if (!chat || chat.webContents.isDestroyed() || event.sender !== chat.webContents || event.senderFrame !== chat.webContents.mainFrame || event.senderFrame.url !== `${ORIGIN}/index.html`) {
    throw new Error("This action is only available in the app window.");
  }
}
function handle<Args extends unknown[]>(channel: string, action: (...args: Args) => unknown) {
  ipcMain.handle(channel, (event, ...args: unknown[]) => { trusted(event); return action(...args as Args); });
}
function emit(event: DesktopEvent) {
  if (chat && !chat.webContents.isDestroyed()) chat.webContents.send("desktop:event", event);
}
function shellChanged() {
  if (platform && window && !window.isDestroyed()) emit({ type: "shell", shell: platform.state() });
}
function owner(): string {
  if (!accounts.owner) throw new Error("Sign in to an organization to use local conversations.");
  return accounts.owner;
}
function conversation(id: string) {
  const item = service.store.get(id);
  if (item.owner !== owner()) throw new Error("Conversation not found in this account.");
  return item;
}
async function openWindow(hosted: Electron.Session): Promise<void> {
  const isolated = session.fromPartition("exp-code-desktop", { cache: false });
  isolated.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  isolated.setPermissionCheckHandler(() => false);
  const assets: Record<string, [string, string]> = {
    "/index.html": ["index.html", "text/html"], "/app.js": ["app.js", "text/javascript"], "/app.css": ["app.css", "text/css"],
    "/fonts/geist.woff2": ["fonts/geist.woff2", "font/woff2"], "/fonts/geist-mono.woff2": ["fonts/geist-mono.woff2", "font/woff2"],
  };
  isolated.protocol.handle("exp-code", async (request) => {
    const url = new URL(request.url);
    const asset = url.host === "app" ? assets[url.pathname] : undefined;
    if (!asset || request.method !== "GET") return new Response("Not found", { status: 404 });
    return new Response(new Uint8Array(await readFile(join(__dirname, "renderer", asset[0]))), { headers: {
      "content-type": asset[1],
      "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; font-src 'self'; connect-src 'none'; base-uri 'none'; form-action 'none'; frame-src 'none'",
      "X-Content-Type-Options": "nosniff",
    } });
  });
  const secureViews = { contextIsolation: true, sandbox: true, nodeIntegration: false, webviewTag: false, navigateOnDragDrop: false };
  window = new BrowserWindow({
    width: 1220, height: 840, minWidth: 780, minHeight: 600, backgroundColor: "#fafafa", title: "EXP Code", show: false,
    icon: join(__dirname, "branding", "experiential.png"),
    webPreferences: { ...secureViews, session: hosted, preload: join(__dirname, "platform-layout.cjs"),
      additionalArguments: ["--exp-platform-origin=" + accounts.origin] },
  });
  chat = new WebContentsView({ webPreferences: {
    ...secureViews, session: isolated, preload: join(__dirname, "preload.cjs"), spellcheck: false,
  } });
  chat.webContents.on("will-navigate", (event) => event.preventDefault());
  chat.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  chat.webContents.on("will-attach-webview", (event) => event.preventDefault());
  platform = new PlatformView(window, chat, accounts.origin, () => accounts.current, () => accounts.refresh(), async () => {
    service.interruptAccount();
    try { await accounts.beforeWebsiteSignOut(); }
    catch {
      if (window && !window.isDestroyed()) void dialog.showMessageBox(window, { type: "warning", message: "Check the desktop key in your platform API keys. The platform could not confirm revocation." });
    }
  }, shellChanged);
  window.once("ready-to-show", () => window?.show());
  await chat.webContents.loadURL(`${ORIGIN}/index.html`);
  platform.show("chat");
}
if (ownsLock) void app.whenReady().then(async () => {
  if (app.commandLine.hasSwitch("no-sandbox")) throw new Error("EXP Code requires Chromium sandboxing. On Linux, enable unprivileged user namespaces or install the Debian package. Remove --no-sandbox from the launcher before trying again.");
  if (!["darwin", "linux"].includes(process.platform)) throw new Error("EXP Code desktop supports macOS and Linux. Use a supported operating system to run the app.");
  const icon = join(__dirname, "branding", "experiential.png");
  app.dock?.setIcon(icon);
  app.setAboutPanelOptions({ applicationName: "EXP Code", iconPath: icon });
  const credentials = new DesktopCredentials(join(app.getPath("userData"), "login.enc"), {
    // Use the verified OS provider in pinned Electron 45. Recheck this adapter before
    // upgrading Electron: its replacement async API does not expose Linux's backend.
    available: async () => safeStorage.isEncryptionAvailable()
      && (process.platform !== "linux" || !["basic_text", "unknown"].includes(safeStorage.getSelectedStorageBackend())),
    encrypt: async (value) => safeStorage.encryptString(value),
    decrypt: async (value) => safeStorage.decryptString(value),
  });
  const hosted = session.fromPartition("persist:exp-code-platform");
  accounts = new PlatformAccountSession(process.env, credentials, (url, options) => hosted.fetch(url, options), (identityChanged) => {
    if (identityChanged) service.interruptAccount();
    shellChanged();
  }, () => hosted.clearStorageData({ origin: accounts.origin }), (message) => {
    const options = { type: "warning" as const, message };
    if (window && !window.isDestroyed()) void dialog.showMessageBox(window, options);
    else void dialog.showMessageBox(options);
  });
  service = new DesktopService(new ConversationStore(join(app.getPath("userData"), "conversations", "by-account")), join(__dirname, "runtime", "desktop-runner.mjs"), process.env, (event) => {
    const id = event.type === "events" ? event.conversationId : event.type === "state" ? event.active?.conversationId : null;
    if (!id || service.store.get(id).owner === accounts.owner) emit(event);
  }, () => accounts.credentials());
  await service.initialize();
  handle("desktop:shell", () => platform!.state());
  handle("desktop:retry-platform", () => platform!.retry());
  handle("desktop:state", async (refreshConnection = false) => {
    const state = await service.state(refreshConnection === true);
    return { ...state, conversations: state.conversations.filter((c) => c.owner === accounts.owner),
      active: state.active && service.store.get(state.active.conversationId).owner === accounts.owner ? state.active : null };
  });
  handle("desktop:history", (id: string) => service.store.history(conversation(id).id));
  handle("desktop:send", async (id: string, prompt: string, model: string) => {
    await accounts.refresh();
    if (accountAction) throw new Error("Finish the account change before sending a message.");
    conversation(id);
    return service.send(id, prompt, model);
  });
  handle("desktop:stop", () => service.stop());
  handle("desktop:preview", (id: string, path: string) => service.store.preview(conversation(id).id, path));
  handle("desktop:reveal", async (id: string, path: string) => shell.showItemInFolder(await workspaceFile(conversation(id).workspace, path)));
  handle("desktop:copy-text", (value: string) => {
    if (typeof value !== "string" || value.length > 1_000_000) throw new Error("This text is too large to copy.");
    clipboard.writeText(value);
  });
  handle("desktop:choose-workspace", async () => {
    const selectedOwner = owner();
    const result = await dialog.showOpenDialog(window!, { title: "Choose a workspace", buttonLabel: "Use this folder", properties: ["openDirectory", "createDirectory"] });
    if (result.canceled || !result.filePaths[0]) return null;
    await accounts.refresh();
    if (owner() !== selectedOwner) throw new Error("The platform account changed. Choose a folder again.");
    return service.store.create(result.filePaths[0], selectedOwner);
  });
  handle("desktop:login", async (expected: PlatformAccount | null) => {
    if (accountAction || service.isBusy()) throw new Error("Finish the current action before signing in.");
    accountAction = true;
    try {
      if (!expected) { platform!.signIn(); return; }
      if (!expected.organization) { platform!.chooseOrganization(); return; }
      await accounts.authorize(expected);
    } finally { accountAction = false; }
  });
  async function signOut() {
    if (accountAction) return;
    accountAction = true;
    service.interruptAccount();
    try {
      const warning = await accounts.logout();
      platform?.signedOut();
      if (warning && window) await dialog.showMessageBox(window, { type: "warning", message: warning });
    } catch (error) {
      if (window) await dialog.showMessageBox(window, { type: "error", message: (error as Error).message });
    } finally { accountAction = false; }
  }
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(process.platform === "darwin" ? [{ label: "EXP Code", submenu: [{ role: "about" as const }, { role: "quit" as const }] }] : []),
    { label: "Account", submenu: [{ label: "Sign out of this device", click: () => { void signOut(); } }] },
    { label: "Edit", submenu: [{ role: "undo" }, { role: "redo" }, { type: "separator" }, { role: "cut" }, { role: "copy" }, { role: "paste" }, { role: "selectAll" }] },
    { label: "View", submenu: [
      { label: "Chat", accelerator: "CmdOrCtrl+1", click: () => platform?.show("chat") },
      { label: "Last platform page", accelerator: "CmdOrCtrl+2", click: () => platform?.show("platform") },
      { label: "Focus other pane", accelerator: "F6", click: () => platform?.focusPane() },
      { label: "Back", accelerator: process.platform === "darwin" ? "Cmd+[" : "Alt+Left", click: () => {
        const history = window?.webContents.navigationHistory;
        if (history?.canGoBack()) history.goBack();
      } },
      { label: "Forward", accelerator: process.platform === "darwin" ? "Cmd+]" : "Alt+Right", click: () => {
        const history = window?.webContents.navigationHistory;
        if (history?.canGoForward()) history.goForward();
      } },
      { type: "separator" }, { role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { role: "togglefullscreen" }] },
  ]));
  await openWindow(hosted);
}).catch((error: Error) => { dialog.showErrorBox("EXP Code could not open", error.message); app.quit(); });
app.on("second-instance", () => { window?.show(); window?.focus(); });
app.on("window-all-closed", () => app.quit());
app.on("before-quit", (event) => {
  if (quitting) return;
  event.preventDefault();
  quitting = true;
  void (service?.close() ?? Promise.resolve()).finally(() => app.quit());
});
