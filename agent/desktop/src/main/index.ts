import { app, BrowserWindow, clipboard, dialog, ipcMain, Menu, nativeTheme, protocol, safeStorage, session, shell, type IpcMainInvokeEvent } from "electron";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { login } from "../../../src/auth/login.js";
import { PLAYWRIGHT_EXTENSION_URL, PLATFORM_CREDITS_URL, type AppearancePreference, type BuiltinConnectorId, type ConnectorId, type ConversationTarget, type CrewChat, type CrewFlags, type CrewSendOptions, type DesktopEvent, type DropEdge, type SkillDraft, type SkillRef, type SkillScope, type ToolDecision } from "../shared.js";
import { desktopEnvironment, desktopGateway } from "./connection.js";
import { DesktopCredentials, type CredentialEncryption } from "./credentials.js";
import { DesktopConnectors } from "./connectors.js";
import { readSkillFile } from "./skills.js";
import { HostBrowserAccess } from "./host-browser-access.js";
import { connectHostBrowser } from "./host-browser-driver.js";
import { DesktopService } from "./service.js";
import { ConversationStore, workspaceFile, writeJson } from "./storage.js";
import { CrewRosterStore } from "./crew.js";
import { CrewFeatureHost } from "./crew-features/host.js";
import { CrewRuns } from "./crew/runs.js";
import { startCrewServices } from "./crew/wiring.js";
import { crewFeatures } from "./crew-features/index.js";
import { desktopVariant, variantProfileName } from "./variant.js";

const ORIGIN = "exp-code://app";
declare const __CONNECTOR_CLIENT_IDS__: Partial<Record<BuiltinConnectorId, string>>;
protocol.registerSchemesAsPrivileged([{ scheme: "exp-code", privileges: { standard: true, secure: true, supportFetchAPI: true } }]);
// Electron uses this name for the profile directory and the OS encryption key.
app.setName("EXP Code");
// An invalid variant falls back to the classic app; the error is shown once the app is ready.
let variantProblem: Error | null = null;
const variant = (() => { try { return desktopVariant(process.env); } catch (error) { variantProblem = error as Error; return "classic"; } })();
const variantProfile = variantProfileName(variant);
if (process.env.EXP_CODE_DESKTOP_DATA) app.setPath("userData", process.env.EXP_CODE_DESKTOP_DATA);
else if (variantProfile) app.setPath("userData", join(app.getPath("appData"), variantProfile));
const appTitle = variant === "crew" ? "exp-code Crew" : "exp-code";
const ownsLock = app.requestSingleInstanceLock();
if (!ownsLock) app.quit();
let window: BrowserWindow | null = null;
let service: DesktopService;
let connectors: DesktopConnectors;
let loginController: AbortController | null = null;
let quitting = false;
let savingAppearance: Promise<void> = Promise.resolve();

function isAppearance(value: unknown): value is AppearancePreference {
  return value === "system" || value === "light" || value === "dark";
}

function windowBackground(): string {
  return nativeTheme.shouldUseDarkColors ? "#1a1a1a" : "#ffffff";
}

function trusted(event: IpcMainInvokeEvent): void {
  if (!window || event.sender !== window.webContents || event.senderFrame !== window.webContents.mainFrame || event.senderFrame.url !== `${ORIGIN}/index.html`) {
    throw new Error("This action is only available in the app window.");
  }
}
function handle<Args extends unknown[]>(channel: string, action: (...args: Args) => unknown) {
  ipcMain.handle(channel, (event, ...args: unknown[]) => { trusted(event); return action(...args as Args); });
}
async function openWindow(): Promise<void> {
  // The composer saves drafts in localStorage for this desktop profile.
  const isolated = session.fromPath(join(app.getPath("userData"), "renderer"), { cache: false });
  isolated.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  isolated.setPermissionCheckHandler(() => false);
  const assets: Record<string, [string, string]> = {
    "/index.html": ["index.html", "text/html"], "/app.js": [variant === "crew" ? "crew.js" : "app.js", "text/javascript"], "/app.css": ["app.css", "text/css"],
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
  window = new BrowserWindow({ width: 1220, height: 840, minWidth: 780, minHeight: 600, backgroundColor: windowBackground(), title: appTitle, show: false, icon: join(__dirname, "branding", "experiential.png"),
    webPreferences: { preload: join(__dirname, "preload.cjs"), session: isolated, contextIsolation: true, sandbox: true, nodeIntegration: false, webviewTag: false, spellcheck: false },
  });
  window.webContents.on("will-navigate", (event) => event.preventDefault());
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.on("will-attach-webview", (event) => event.preventDefault());
  window.on("close", () => isolated.flushStorageData());
  nativeTheme.on("updated", () => {
    if (window && !window.isDestroyed()) window.setBackgroundColor(windowBackground());
  });
  window.once("ready-to-show", () => window?.show());
  await window.loadURL(`${ORIGIN}/index.html`);
}
if (ownsLock) void app.whenReady().then(async () => {
  if (variantProblem) throw variantProblem;
  if (app.commandLine.hasSwitch("no-sandbox")) throw new Error("exp-code requires Chromium sandboxing. On Linux, enable unprivileged user namespaces or install the Debian package. Remove --no-sandbox from the launcher before trying again.");
  if (!["darwin", "linux"].includes(process.platform)) throw new Error("exp-code desktop supports macOS and Linux. Use a supported operating system to run the app.");
  const icon = join(__dirname, "branding", "experiential.png");
  app.dock?.setIcon(icon);
  app.setAboutPanelOptions({ applicationName: appTitle, iconPath: icon });
  const encryption: CredentialEncryption = {
    // Use the verified OS provider in pinned Electron 45. Recheck this adapter before
    // upgrading Electron: its replacement async API does not expose Linux's backend.
    available: async () => safeStorage.isEncryptionAvailable()
      && (process.platform !== "linux" || !["basic_text", "unknown"].includes(safeStorage.getSelectedStorageBackend())),
    encrypt: async (value) => safeStorage.encryptString(value),
    decrypt: async (value) => safeStorage.decryptString(value),
  };
  const credentials = new DesktopCredentials(join(app.getPath("userData"), "login.enc"), encryption);
  const emit = (event: DesktopEvent) => {
    if (window && !window.isDestroyed()) window.webContents.send("desktop:event", event);
  };
  connectors = new DesktopConnectors({
    directory: join(app.getPath("userData"), "connectors"), encryption, open: url => shell.openExternal(url),
    clientIds: { github: process.env.EXP_CODE_GITHUB_CLIENT_ID || __CONNECTOR_CLIENT_IDS__.github, slack: process.env.EXP_CODE_SLACK_CLIENT_ID || __CONNECTOR_CLIENT_IDS__.slack },
    changed: () => emit({ type: "connectors-changed" }),
    account: async () => {
      const saved = await credentials.read();
      return saved && desktopGateway(process.env, saved) ? saved.catalogId : null;
    },
  });
  handle("desktop:connectors", () => connectors.statuses());
  handle("desktop:connector-connect", (id: ConnectorId, client?: string) => {
    if (loginController) throw new Error("Finish signing in to exp-code first.");
    return connectors.connect(id, client);
  });
  handle("desktop:connector-add", (name: unknown, url: unknown) => {
    if (loginController) throw new Error("Finish signing in to exp-code first.");
    return connectors.addCustom(name, url);
  });
  handle("desktop:connector-cancel", (id: ConnectorId) => connectors.cancel(id));
  handle("desktop:connector-disconnect", (id: ConnectorId) => {
    if (loginController) throw new Error("Finish signing in to exp-code first.");
    return connectors.disconnect(id);
  });
  handle("desktop:tool-reviews", () => service.approvals.list());
  handle("desktop:tool-decide", (id: string, decision: ToolDecision) => service.approvals.decide(id, decision));
  const browser = new HostBrowserAccess(join(app.getPath("userData"), "browser-access.json"), async (title, signal) => {
    if (!window || window.isDestroyed() || signal.aborted || quitting) return false;
    const result = await dialog.showMessageBox(window, {
      type: "question", buttons: ["Cancel", "Allow for this chat"], defaultId: 0, cancelId: 0, signal,
      message: "Allow exp-code to use your browser for this chat?",
      detail: `Chat: ${title.replace(/[\p{Cc}\p{Cf}]/gu, " ").slice(0, 80)}\n\nIn Chrome, choose tabs to share with this chat. The Playwright Extension puts them in a colored group named for the chat. You can use the same pages and drag tabs into or out of the group. Shared tab titles, sites, and the pages the chat reads go to the selected model. Choose Take control to disconnect.`,
    });
    return result.response === 1;
  }, connectHostBrowser, () => {
    if (window && !window.isDestroyed()) window.webContents.send("desktop:event", { type: "browser-chats", chats: browser.activeChats });
  });
  await browser.initialize();
  handle("desktop:browser-access", (enabled?: unknown) => browser.setting(enabled));
  handle("desktop:take-browser-control", (id: string) => browser.end(id));
  service = new DesktopService(new ConversationStore(join(app.getPath("userData"), "conversations")), join(__dirname, "runtime", "desktop-runner.mjs"), process.env, emit, () => credentials.read(), process.execPath, browser, connectors);
  await service.initialize();
  if (variant === "crew") {
    const crew = new CrewRosterStore(join(app.getPath("userData"), "crew"), {
      store: service.store,
      send: (target, prompt, model, skill, additions) => {
        if (loginController) throw new Error("Finish or cancel sign-in before sending a message.");
        return service.send(target, prompt, model, skill, additions);
      },
      deleteConversation: (id) => service.changeConversation(id, "delete"),
      connectedAccounts: () => connectors.connectedAccounts(),
      confirm: async (message, detail, action) => (await dialog.showMessageBox(window!, { type: "warning", buttons: ["Cancel", action], defaultId: 0, cancelId: 0, message, detail })).response === 1,
      copySkills: async (from, to) => {
        for (const skill of await service.skills.list(from)) {
          if (skill.scope === "chat") await service.skills.save(to, "chat", await service.skills.read(from, skill), true);
        }
      },
      changed: () => emit({ type: "crew-roster" }),
    });
    await crew.load();
    const runs = new CrewRuns(join(app.getPath("userData"), "crew"), crew, {
      isWorking: (id) => service.isWorking(id), stop: (id) => service.stop(id), steer: (id, text) => service.steer(id, text),
      conversation: (id) => service.store.get(id), changed: (items) => emit({ type: "crew-queue", items }),
      report: (message) => emit({ type: "error", message }),
    });
    await runs.load();
    crew.scheduler = runs;
    service.listen({ ended: (run) => runs.ended(run.conversationId) });
    service.approvals.trusted = (id) => crew.trusts(id);
    service.listed = (conversation) => crew.chatFor(conversation.id) !== null;
    app.on("before-quit", () => { void crew.flushRemovals(); });
    handle("desktop:crew-roster", () => crew.roster());
    handle("desktop:crew-save-bot", (id: string | null, draft: unknown) => crew.saveBot(id, draft));
    handle("desktop:crew-duplicate-bot", (id: string) => crew.duplicateBot(id));
    handle("desktop:crew-remove-bot", (id: string) => crew.removeBot(id));
    handle("desktop:crew-save-channel", (id: string | null, draft: unknown) => crew.saveChannel(id, draft));
    handle("desktop:crew-remove-channel", (id: string) => crew.removeChannel(id));
    handle("desktop:crew-set-flags", (chat: CrewChat, flags: CrewFlags) => crew.setFlags(chat, flags));
    handle("desktop:crew-mark-read", (chat: CrewChat) => crew.markRead(chat));
    handle("desktop:crew-speakers", (id: string) => crew.speakers(id));
    handle("desktop:crew-set-connectors", (id: string, ids: unknown) => crew.setConnectors(id, ids));
    handle("desktop:crew-send", (chat: CrewChat, prompt: string, skill?: SkillRef, options?: CrewSendOptions) => crew.send(chat, prompt, skill, options));
    handle("desktop:crew-patch-bot", (id: string, patch: unknown) => crew.patchBot(id, patch));
    handle("desktop:crew-restore-bot", (id: string) => crew.restoreBot(id));
    handle("desktop:crew-archive-bot", (id: string, archived: unknown) => crew.archiveBot(id, archived));
    handle("desktop:crew-pause-all", (paused: unknown) => crew.pauseAll(paused));
    handle("desktop:crew-move", (move: unknown) => crew.move(move));
    handle("desktop:crew-new-thread", (id: string, folder?: unknown) => crew.newThread(id, folder));
    handle("desktop:crew-rename-thread", (chat: CrewChat, title: unknown) => crew.renameThread(chat, title));
    handle("desktop:crew-set-main-thread", (chat: CrewChat) => crew.setMainThread(chat));
    handle("desktop:crew-archive-thread", (chat: CrewChat, archived: unknown) => crew.archiveThread(chat, archived));
    handle("desktop:crew-delete-thread", (chat: CrewChat) => crew.deleteThread(chat));
    handle("desktop:crew-settings", () => crew.settings());
    handle("desktop:crew-save-settings", (value: unknown) => crew.saveSettings(value));
    handle("desktop:crew-queue", () => runs.list());
    handle("desktop:crew-cancel-queued", (id: string) => runs.cancel(id));
    handle("desktop:crew-steer-queued", (id: string) => runs.steer(id));
    handle("desktop:crew-retry-queued", (id: string) => runs.retry(id));
    handle("desktop:crew-stop-bot", async (id: string) => {
      const bot = crew.bot(id);
      await runs.halt(bot.id);
      // Turns started before the scheduler knew of them, such as a channel turn a feature started.
      await Promise.all(crew.conversationsOf(bot).map((conversation) => service.stop(conversation)));
    });
    const services = await startCrewServices({
      root: join(app.getPath("userData"), "crew"), crew, runs, service, emit, handle,
      confirm: async (message, detail, action) => (await dialog.showMessageBox(window!, { type: "warning", buttons: ["Cancel", action], defaultId: 0, cancelId: 0, message, detail })).response === 1,
      reveal: (path) => shell.showItemInFolder(path),
      chooseFolder: async () => {
        const result = await dialog.showOpenDialog(window!, { properties: ["openDirectory", "createDirectory"] });
        return result.canceled ? null : result.filePaths[0] ?? null;
      },
      gateway: async () => {
        const gateway = desktopGateway(process.env, await credentials.read());
        if (!gateway) throw new Error("Sign in with Experiential to connect to the remote gateway.");
        return gateway;
      },
      models: async () => (await service.state()).models,
    });
    // Each feature registers its own handlers (`desktop:crew-<feature>:<name>`), data folder and hooks.
    await new CrewFeatureHost(crewFeatures, {
      services,
      root: join(app.getPath("userData"), "crew"), roster: crew, listen: (listener) => service.listen(listener), emit,
      handle: (channel, action) => handle(channel, action),
      send: (chat, prompt) => {
        if (loginController) throw new Error("Finish or cancel sign-in before sending a message.");
        return crew.send(chat, prompt);
      },
    }).start();
  }
  const appearancePath = join(app.getPath("userData"), "appearance.json");
  try {
    const saved: unknown = JSON.parse(await readFile(appearancePath, "utf8"));
    if (isAppearance(saved)) nativeTheme.themeSource = saved;
  } catch {
    // A missing or unreadable preference leaves the app following the OS.
  }
  handle("desktop:appearance", async (preference?: unknown) => {
    if (preference === undefined) {
      await savingAppearance;
      return nativeTheme.themeSource;
    }
    if (!isAppearance(preference)) throw new Error("Choose System, Light, or Dark.");
    const change = savingAppearance.then(async () => {
      await writeJson(appearancePath, preference);
      nativeTheme.themeSource = preference;
    });
    savingAppearance = change.catch(() => {});
    await change;
    return preference;
  });
  handle("desktop:state", (refreshConnection = false) => service.state(refreshConnection === true));
  handle("desktop:account-usage", () => service.accountUsage());
  handle("desktop:open-browser-extension", () => shell.openExternal(PLAYWRIGHT_EXTENSION_URL));
  handle("desktop:open-credits", () => shell.openExternal(PLATFORM_CREDITS_URL));
  handle("desktop:about", () => ({ version: app.getVersion(), electron: process.versions.electron, chrome: process.versions.chrome, node: process.versions.node, platform: `${process.platform} ${process.arch}` }));
  handle("desktop:open-notices", async () => {
    const problem = await shell.openPath(join(__dirname, "THIRD_PARTY_NOTICES.txt"));
    if (problem) throw new Error("Could not open the open-source notices.");
  });
  handle("desktop:history", (id: string) => service.store.history(id));
  handle("desktop:skills", (id: string | null) => service.skills.list(id));
  handle("desktop:read-skill", (id: string | null, skill: SkillRef) => service.skills.read(id, skill));
  handle("desktop:save-skill", (id: string | null, scope: SkillScope, draft: SkillDraft, create: boolean) => service.skills.save(id, scope, draft, create));
  handle("desktop:remove-skill", (id: string | null, skill: SkillRef) => service.skills.remove(id, skill));
  handle("desktop:import-skill", async () => {
    const result = await dialog.showOpenDialog(window!, { title: "Import skill instructions", properties: ["openFile"], filters: [{ name: "Markdown skill", extensions: ["md"] }] });
    return result.canceled || !result.filePaths[0] ? null : readSkillFile(result.filePaths[0]);
  });
  handle("desktop:send", (target: ConversationTarget, prompt: string, model: string, skill?: SkillRef) => {
    if (loginController) throw new Error("Finish or cancel sign-in before sending a message.");
    return service.send(target, prompt, model, skill);
  });
  handle("desktop:stop", (id: unknown) => {
    if (typeof id !== "string") throw new Error("Choose the conversation to stop.");
    return service.stop(id);
  });
  handle("desktop:preview", (id: string, path: string) => service.store.preview(id, path));
  handle("desktop:reveal", async (id: string, path: string) => shell.showItemInFolder(await workspaceFile(await service.store.workingDirectory(id), path)));
  handle("desktop:copy-text", (value: string) => {
    if (typeof value !== "string" || value.length > 1_000_000) throw new Error("This text is too large to copy.");
    clipboard.writeText(value);
  });
  handle("desktop:choose-workspace", async () => {
    const result = await dialog.showOpenDialog(window!, { title: "Add a project folder", buttonLabel: "Add project", properties: ["openDirectory", "createDirectory"] });
    if (result.canceled || !result.filePaths[0]) return null;
    return service.store.openProject(result.filePaths[0]);
  });
  handle("desktop:fork-conversation", (id: string) => service.changeConversation(id, "fork"));
  handle("desktop:refresh-connectors", (id: string) => {
    if (loginController) throw new Error("Finish signing in to exp-code first.");
    return service.changeConversation(id, "refresh-connectors");
  });
  handle("desktop:move-conversation", (id: string, targetId: string, edge: DropEdge) => service.store.moveConversation(id, targetId, edge));
  handle("desktop:set-archived", (id: string, archived: boolean) => {
    if (typeof archived !== "boolean") throw new Error("Invalid archive state.");
    return service.changeConversation(id, archived ? "archive" : "restore");
  });
  handle("desktop:delete-conversation", async (id: string) => {
    const thread = service.store.get(id);
    const { response } = await dialog.showMessageBox(window!, {
      type: "warning", buttons: ["Cancel", "Delete conversation"], defaultId: 0, cancelId: 0,
      message: `Delete “${thread.title}”?`,
      detail: thread.temporary ? "This permanently deletes the conversation, its history, and all files in its temporary folder." : "This permanently deletes the local conversation, its transcript, and its run history. Your project files are kept."
    });
    if (response !== 1) return false;
    await service.changeConversation(id, "delete");
    return true;
  });
  handle("desktop:cancel-login", () => { loginController?.abort(); });
  handle("desktop:login", async () => {
    if (loginController) throw new Error("A sign-in is already open. Finish it in your browser or cancel it.");
    if (service.isBusy()) throw new Error("Stop the current run before switching accounts.");
    browser.endAll();
    loginController = new AbortController();
    let error = "Sign-in did not finish. Try again.";
    try {
      service.approvals.clear();
      await connectors.reset();
      const code = await login({ env: desktopEnvironment(process.env), stdin: process.stdin, out: () => {}, err: (text) => { error = text.trim(); }, signal: loginController.signal,
        requestAccountLabel: true,
        saveCredentials: (value, signal) => credentials.save(value, signal),
        openBrowser: async (url) => { await shell.openExternal(url); return true; },
      }, { noBrowser: false });
      if (code !== 0) throw new Error(error);
    } finally { loginController = null; emit({ type: "connectors-changed" }); }
  });
  const settingsItem = { id: "settings", label: "Settings…", accelerator: "CmdOrCtrl+,", click: () => emit({ type: "open-settings" }) };
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(process.platform === "darwin" ? [{ label: appTitle, submenu: [{ role: "about" as const, label: `About ${appTitle}` }, { type: "separator" as const }, settingsItem, { type: "separator" as const }, { role: "quit" as const, label: `Quit ${appTitle}` }] }] : [{ label: "File", submenu: [settingsItem, { type: "separator" as const }, { role: "quit" as const }] }]),
    { label: "Edit", submenu: [{ role: "undo" }, { role: "redo" }, { type: "separator" }, { role: "cut" }, { role: "copy" }, { role: "paste" }, { role: "selectAll" }] },
    { label: "View", submenu: [{ role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { role: "togglefullscreen" }] },
  ]));
  await openWindow();
}).catch((error: Error) => { dialog.showErrorBox("exp-code could not open", error.message); app.quit(); });
app.on("second-instance", () => { window?.show(); window?.focus(); });
app.on("window-all-closed", () => app.quit());
app.on("before-quit", (event) => {
  if (quitting) return;
  event.preventDefault();
  quitting = true;
  loginController?.abort();
  void Promise.allSettled([connectors?.reset(), service?.close(), savingAppearance]).then(() => app.quit());
});
