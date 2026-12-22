// First: EXP_CODE_DESKTOP_HEADLESS=1 (tests, screenshots) patches Electron before anything opens a window.
import { headless } from "./desktop-headless.js";
import { app, BrowserWindow, clipboard, dialog, ipcMain, Menu, nativeTheme, protocol, safeStorage, session, shell, type IpcMainInvokeEvent } from "electron";
import { readFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { login } from "../../../src/auth/login.js";
import { PLAYWRIGHT_EXTENSION_URL, PLATFORM_CREDITS_URL, type AppearancePreference, type BuiltinConnectorId, type ConnectorId, type ConversationTarget, type CustomServerSpec, type DesktopEvent, type DropEdge, type SkillDraft, type SkillRef, type SkillScope, type ToolDecision } from "../shared.js";
import { desktopEnvironment, desktopGateway } from "./connection.js";
import { DesktopCredentials, type CredentialEncryption } from "./credentials.js";
import { addUrlServer, DesktopConnectors } from "./connectors.js";
import { useEnvironmentProxy } from "./connector-proxy.js";
import { readSkillFile } from "./skills.js";
import { HostBrowserAccess } from "./host-browser-access.js";
import { ShellConfinement } from "./shell-confinement.js";
import { connectHostBrowser } from "./host-browser-driver.js";
import { DesktopService } from "./service.js";
import { ConversationStore, workspaceFile, writeJson } from "./storage.js";
import { FollowUps } from "./follow-ups.js";
import { projectFacts } from "./home-facts.js";
import { firstNameFromEmail, type HomeFacts } from "../home.js";
import { osEncryption } from "./os-encryption.js";
import { bundleOf, legacyBundleToMention, markLegacyHintShown } from "./legacy-bundle.js";

const ORIGIN = "exp-code://app";
const WINDOW_SIZE = { width: 1220, height: 840 };
declare const __CONNECTOR_CLIENT_IDS__: Partial<Record<BuiltinConnectorId, string>>;
protocol.registerSchemesAsPrivileged([{ scheme: "exp-code", privileges: { standard: true, secure: true, supportFetchAPI: true } }]);
// The profile keeps the name it had before the app was called Exp Desktop. Electron derives the OS
// encryption key from this name, and the data folder is pinned to it explicitly, so neither moves
// with the bundle name. The folder also holds the single-instance lock, so older and newer bundles
// never run at once.
const PROFILE_NAME = "EXP Code";
app.setName(PROFILE_NAME);
app.setPath("userData", process.env.EXP_CODE_DESKTOP_DATA || join(app.getPath("appData"), PROFILE_NAME));
const appTitle = "Exp Desktop";
const ownsLock = app.requestSingleInstanceLock();
if (!ownsLock) app.quit();
let window: BrowserWindow | null = null;
let service: DesktopService;
let connectors: DesktopConnectors;
let stopConnectorHealth: () => void = () => {};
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
  window = new BrowserWindow({ width: WINDOW_SIZE.width, height: WINDOW_SIZE.height, minWidth: 780, minHeight: 600, backgroundColor: windowBackground(), title: appTitle, show: false, icon: join(__dirname, "branding", "experiential.png"),
    webPreferences: { preload: join(__dirname, "preload.cjs"), session: isolated, contextIsolation: true, sandbox: true, nodeIntegration: false, webviewTag: false, spellcheck: false },
  });
  // The OS fits a new window to the display; a headless (test) window takes its full size on any display,
  // so the layout is the same on a small CI screen as on a desktop.
  if (headless) window.setSize(WINDOW_SIZE.width, WINDOW_SIZE.height);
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
/** Once per profile, says an earlier release's bundle can be deleted. Never touches that bundle. */
async function mentionLegacyBundle(): Promise<void> {
  try {
    const old = await legacyBundleToMention({ applicationFolders: ["/Applications", join(app.getPath("home"), "Applications")],
      currentBundle: bundleOf(process.execPath), dataDirectory: app.getPath("userData") });
    if (!old || !window || window.isDestroyed()) return;
    await markLegacyHintShown(app.getPath("userData"), old);
    const name = basename(old, ".app");
    const { response } = await dialog.showMessageBox(window, { type: "info", buttons: ["OK", "Show in Finder"], defaultId: 0, cancelId: 0,
      message: `You can delete the old ${name} app`,
      detail: `Exp Desktop replaces ${name}. Your chats, settings and sign-in are already here. Exp Desktop does not remove the old app; move it to the Trash when you like.` });
    if (response === 1) shell.showItemInFolder(old);
  } catch { /* A hint only: never block startup. */ }
}
if (ownsLock) void app.whenReady().then(async () => {
  if (app.commandLine.hasSwitch("no-sandbox")) throw new Error("Exp Desktop requires Chromium sandboxing. On Linux, enable unprivileged user namespaces or install the Debian package. Remove --no-sandbox from the launcher before trying again.");
  if (!["darwin", "linux"].includes(process.platform)) throw new Error("Exp Desktop supports macOS and Linux. Use a supported operating system to run the app.");
  const icon = join(__dirname, "branding", "experiential.png");
  app.dock?.setIcon(icon);
  app.setAboutPanelOptions({ applicationName: appTitle, iconPath: icon });
  const encryption: CredentialEncryption = osEncryption(safeStorage);
  const credentials = new DesktopCredentials(join(app.getPath("userData"), "login.enc"), encryption);
  const emit = (event: DesktopEvent) => {
    if (window && !window.isDestroyed()) window.webContents.send("desktop:event", event);
  };
  useEnvironmentProxy();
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
    if (loginController) throw new Error("Finish signing in to Exp Desktop first.");
    return connectors.connect(id, client);
  });
  handle("desktop:connector-add", (name: unknown, url: unknown) => {
    if (loginController) throw new Error("Finish signing in to Exp Desktop first.");
    return addUrlServer(connectors, name, url);
  });
  handle("desktop:connector-cancel", (id: ConnectorId) => connectors.cancel(id));
  handle("desktop:connector-disconnect", (id: ConnectorId) => {
    if (loginController) throw new Error("Finish signing in to Exp Desktop first.");
    return connectors.disconnect(id);
  });
  handle("desktop:tool-reviews", () => service.approvals.list());
  handle("desktop:tool-decide", (id: string, decision: ToolDecision) => service.approvals.decide(id, decision));
  const signedInFirst = () => { if (loginController) throw new Error("Finish signing in to Exp Desktop first."); };
  handle("desktop:connector-add-server", (spec: unknown, options: unknown) => {
    signedInFirst();
    const { enabled, test, preset } = (options ?? {}) as { enabled?: unknown; test?: unknown; preset?: unknown };
    if (typeof enabled !== "boolean") throw new Error("Say whether the server starts on or off.");
    return connectors.addCustomServer(spec as CustomServerSpec, { enabled, test: test === true, ...(typeof preset === "string" ? { preset } : {}) });
  });
  handle("desktop:connector-update-server", (id: unknown, spec: unknown, options: unknown) => { signedInFirst(); return connectors.updateCustomServer(id, spec as CustomServerSpec, (options ?? {}) as object); });
  handle("desktop:connector-test", (id: unknown) => { signedInFirst(); return connectors.test(id); });
  handle("desktop:connector-enabled", (id: unknown, enabled: unknown) => { signedInFirst(); return connectors.setEnabled(id, enabled); });
  handle("desktop:connector-options", (id: unknown, options: unknown) => connectors.setOptions(id, (options ?? {}) as object));
  handle("desktop:connector-add-account", (id: unknown, label: unknown) => { signedInFirst(); return connectors.addAccount(id, label); });
  handle("desktop:connector-reconnect-account", (id: unknown, connectionId: unknown) => { signedInFirst(); return connectors.reconnectAccount(id, connectionId); });
  handle("desktop:connector-disconnect-account", (id: unknown, connectionId: unknown) => connectors.disconnectAccount(id, connectionId));
  handle("desktop:connector-reopen-sign-in", (id: unknown) => connectors.reopenSignIn(id));
  handle("desktop:connector-complete-sign-in", (id: unknown, url: unknown) => connectors.completeSignIn(id, url));
  handle("desktop:tool-grants", (filter: unknown) => {
    const { conversationId, provider } = (filter ?? {}) as { conversationId?: unknown; provider?: unknown };
    return service.approvals.savedGrants({ conversationId: typeof conversationId === "string" ? conversationId : undefined, provider: typeof provider === "string" ? provider : undefined });
  });
  handle("desktop:tool-grant-remove", (id: unknown) => service.approvals.removeGrant(id));
  const confinement = new ShellConfinement(join(app.getPath("userData"), "shell-confinement.json"));
  const browser = new HostBrowserAccess(join(app.getPath("userData"), "browser-access.json"), async (title, signal) => {
    if (!window || window.isDestroyed() || signal.aborted || quitting) return false;
    const result = await dialog.showMessageBox(window, {
      type: "question", buttons: ["Cancel", "Allow for this chat"], defaultId: 0, cancelId: 0, signal,
      message: "Allow Exp Desktop to use your browser for this chat?",
      detail: `Chat: ${title.replace(/[\p{Cc}\p{Cf}]/gu, " ").slice(0, 80)}\n\nIn Chrome, choose tabs to share with this chat. The Playwright Extension puts them in a colored group named for the chat. You can use the same pages and drag tabs into or out of the group. Shared tab titles, sites, and the pages the chat reads go to the selected model. Choose Take control to disconnect.`,
    });
    return result.response === 1;
  }, connectHostBrowser, () => {
    if (window && !window.isDestroyed()) window.webContents.send("desktop:event", { type: "browser-chats", chats: browser.activeChats });
  });
  await browser.initialize();
  handle("desktop:browser-access", (enabled?: unknown) => browser.setting(enabled));
  handle("desktop:shell-confinement", (enabled?: unknown) => confinement.setting(enabled));
  handle("desktop:take-browser-control", (id: string) => browser.end(id));
  service = new DesktopService(new ConversationStore(join(app.getPath("userData"), "conversations")), join(__dirname, "runtime", "desktop-runner.mjs"), process.env, emit, () => credentials.read(), process.execPath, browser, connectors);
  service.confinement = confinement;
  await service.initialize();
  // "Always allow" grants are kept per conversation.
  await service.approvals.persistTo(join(app.getPath("userData"), "tool-grants.json"))
    .catch((error: Error) => emit({ type: "error", message: error.message }));
  service.listen({ deleted: (id) => void service.approvals.forget(id) });
  stopConnectorHealth = connectors.startHealthChecks();
  // Messages sent while a turn runs wait here and start in order once it ends.
  const followUps = new FollowUps(join(app.getPath("userData"), "follow-ups.json"), {
    isWorking: (id) => service.isWorking(id), steer: (id, text) => service.steer(id, text),
    start: (id, text, model) => {
      if (loginController) throw new Error("Finish or cancel sign-in before sending a message.");
      // Saved like a sent message, so Retry on a queued turn rewinds before sending it again.
      return service.send(id, text, model, undefined, { rerunnable: true });
    },
    changed: (items) => emit({ type: "follow-ups", items }), report: (message) => emit({ type: "error", message }),
  });
  await followUps.load();
  service.listen({ ended: (run) => followUps.ended(run.conversationId, run.status), deleted: (id) => void followUps.forget(id) });
  handle("desktop:follow-ups", () => followUps.list());
  handle("desktop:follow-up-add", (id: string, text: string, model: string) => followUps.add(id, text, model));
  handle("desktop:follow-up-remove", (id: string) => followUps.remove(id));
  handle("desktop:follow-up-steer", (id: string) => followUps.steer(id));
  handle("desktop:follow-up-resume", (id: string) => followUps.resume(id));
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
  // The empty conversation screen's facts: local and bounded (no network, no model call).
  handle("desktop:home-facts", async (target: unknown): Promise<HomeFacts> => {
    const { conversationId, project } = (target ?? {}) as { conversationId?: unknown; project?: unknown };
    const conversation = typeof conversationId === "string" ? service.store.conversations.find((entry) => entry.id === conversationId) : undefined;
    // Only a folder the person added as a project, never a path the window names.
    const folder = conversation ? (conversation.temporary ? null : conversation.workspace)
      : typeof project === "string" && service.store.projects.includes(project) ? project : null;
    const saved = await credentials.read().catch(() => null);
    const recent = service.store.savedConversations
      .filter((entry) => entry.id !== conversation?.id && !entry.archived && entry.runs.length > 0 && (folder ? !entry.temporary && entry.workspace === folder : !!entry.temporary))
      .sort((a, b) => b.updatedAt - a.updatedAt).slice(0, 3).map((entry) => ({ id: entry.id, title: entry.title }));
    return { firstName: firstNameFromEmail(saved?.accountEmail), project: folder ? await projectFacts(folder) : null, recent };
  });
  handle("desktop:skills", (id: string | null) => service.skills.list(id));
  handle("desktop:read-skill", (id: string | null, skill: SkillRef) => service.skills.read(id, skill));
  handle("desktop:save-skill", (id: string | null, scope: SkillScope, draft: SkillDraft, create: boolean) => service.skills.save(id, scope, draft, create));
  handle("desktop:remove-skill", (id: string | null, skill: SkillRef) => service.skills.remove(id, skill));
  handle("desktop:import-skill", async () => {
    const result = await dialog.showOpenDialog(window!, { title: "Import skill instructions", properties: ["openFile"], filters: [{ name: "Markdown skill", extensions: ["md"] }] });
    return result.canceled || !result.filePaths[0] ? null : readSkillFile(result.filePaths[0]);
  });
  handle("desktop:send", async (target: ConversationTarget, prompt: string, model: string, skill?: SkillRef) => {
    if (loginController) throw new Error("Finish or cancel sign-in before sending a message.");
    const conversation = await service.send(target, prompt, model, skill, { rerunnable: true });
    // A new message lets a queue the person stopped go on, after this turn.
    await followUps.resume(conversation.id);
    return conversation;
  });
  handle("desktop:steer", (id: unknown, text: unknown) => {
    if (typeof id !== "string" || typeof text !== "string") throw new Error("Choose the conversation to send into.");
    return service.steer(id, text);
  });
  handle("desktop:retry", async (id: unknown, model: unknown) => {
    if (typeof id !== "string") throw new Error("Choose the conversation to try again.");
    if (model !== undefined && typeof model !== "string") throw new Error("Choose a model.");
    if (loginController) throw new Error("Finish or cancel sign-in before sending a message.");
    const conversation = await service.retry(id, model);
    // Like a new message, a retry lets a queue the person stopped go on, after this turn.
    await followUps.resume(conversation.id);
    return conversation;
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
    if (loginController) throw new Error("Finish signing in to Exp Desktop first.");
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
  if (process.platform === "darwin" && app.isPackaged && !headless) void mentionLegacyBundle();
}).catch((error: Error) => {
  dialog.showErrorBox("Exp Desktop could not open", error.message); app.quit();
});
app.on("second-instance", () => {
  window?.show(); window?.focus();
});
app.on("window-all-closed", () => app.quit());
app.on("before-quit", (event) => {
  if (quitting) return;
  event.preventDefault();
  quitting = true;
  loginController?.abort();
  stopConnectorHealth();
  void Promise.allSettled([connectors?.reset(), service?.close(), savingAppearance]).then(() => app.quit());
});
