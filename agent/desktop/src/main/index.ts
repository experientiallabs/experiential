// First: EXP_CODE_DESKTOP_HEADLESS=1 (tests, screenshots) patches Electron before anything opens a window.
import { recoverDamagedRoster, restoreRosterCopy } from "./crew/roster-recovery.js";
import { headless as testWindows } from "./desktop-headless.js";
import { app, BrowserWindow, clipboard, ClipboardItem, dialog, ipcMain, Menu, nativeImage, nativeTheme, protocol, safeStorage, session, shell, type IpcMainInvokeEvent } from "electron";
import { readFile, writeFile } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import { localeFor } from "../renderer/crew/locales/index.js";
import { login } from "../../../src/auth/login.js";
import { platformUrl } from "../../../src/auth/loopback.js";
import { CREW_STOP_ALL_GRACE_MS, PLAYWRIGHT_EXTENSION_URL, PLATFORM_CREDITS_URL, type AppearancePreference, type BuiltinConnectorId, type ConnectorId, type ConversationTarget, type CrewChat, type CustomServerSpec, type CrewFlags, type CrewSendOptions, type DesktopEvent, type DropEdge, type SkillDraft, type SkillRef, type SkillScope, type ToolDecision } from "../shared.js";
import { desktopEnvironment, desktopGateway } from "./connection.js";
import { DesktopCredentials, type CredentialEncryption } from "./credentials.js";
import { addUrlServer, DesktopConnectors } from "./connectors.js";
import { useEnvironmentProxy } from "./connector-proxy.js";
import { readSkillFile } from "./skills.js";
import { HostBrowserAccess } from "./host-browser-access.js";
import { ShellConfinement } from "./shell-confinement.js";
import { connectHostBrowser } from "./host-browser-driver.js";
import { DesktopService } from "./service.js";
import { CloudSessions, cloudSessionsNow, setCloudSessions } from "./cloud-sessions.js";
import { ConversationStore, workspaceFile, writeJson } from "./storage.js";
import { FollowUps } from "./follow-ups.js";
import { projectFacts } from "./home-facts.js";
import { firstNameFromAbout, firstNameFromEmail, type HomeFacts } from "../home.js";
import { CrewRosterStore } from "./crew.js";
import { installBotApprovals } from "./crew-approvals.js";
import { CrewFeatureHost } from "./crew-features/host.js";
import { CrewRuns } from "./crew/scheduler.js";
import { startCrewServices } from "./crew/wiring.js";
import { crewFeatures } from "./crew-features/index.js";
import { conversationActions } from "./crew/conversation-actions.js";
import { HtmlPreviews } from "./crew/chat/web.js";
import { AttachmentStaging } from "./crew/chat/attachments.js";
import { audioOnly, microphoneStatus, requestMicrophone } from "./crew-features/microphone.js";
import { desktopVariant, variantProfileName } from "./variant.js";
import { attachCrewShell, crewLinkIn, launchedHidden, listenForCrewLinks, type CrewShellWiring } from "./crew-features/shell/electron.js";
import { onPointAtSomethingChanged, pointAtSomething } from "./crew-features/computer.js";
import { attachCrewAppearance, savedWindowBounds, savedWindowFrame, type CrewAppearanceWiring } from "./crew-features/appearance/electron.js";
import { closeShareControl } from "./crew-features/share.js";
import { closeBotApi } from "./crew-features/botapi.js";
import { crewBotIdFor, crewHeadless, quitOnSignals } from "./crew/headless.js";
import { applyStagedRestore } from "./crew/backup-restore.js";
import { localAppSchemePrivileges, serveLocalAppFrames } from "./crew/local-apps-electron.js";
import { configureChatApps } from "./crew/local-apps-mcp.js";
import { transcribe } from "./transcription.js";
import { installSetupHost } from "./setup/host.js";
import { osEncryption } from "./os-encryption.js";
import { bundleOf, legacyBundleToMention, markLegacyHintShown } from "./legacy-bundle.js";
import { appMenuTemplate } from "./app-menu.js";
import { rendererRecovery } from "./renderer-recovery.js";
import { recordStartupFailure, startupFailureDialog } from "./startup-failure.js";
import { markWindowReady } from "./startup-timing.js";
import { mergePath, readLoginPath } from "./login-path.js";
import { runningShell } from "./crew-features/shell/index.js";

const ORIGIN = "exp-code://app";
const WINDOW_SIZE = { width: 1220, height: 840 };
declare const __CONNECTOR_CLIENT_IDS__: Partial<Record<BuiltinConnectorId, string>>;
protocol.registerSchemesAsPrivileged([{ scheme: "exp-code", privileges: { standard: true, secure: true, supportFetchAPI: true } }, localAppSchemePrivileges]);
// The profile keeps the name it had before the app was called Exp Desktop. Electron derives the OS
// encryption key from this name, and the data folder is pinned to it explicitly, so neither moves
// with the bundle name. The folder also holds the single-instance lock, so older and newer bundles
// never run at once.
const PROFILE_NAME = "EXP Code";
app.setName(PROFILE_NAME);
// An invalid variant falls back to the classic app; the error is shown once the app is ready.
let variantProblem: Error | null = null;
// A Crew link (exp-crew://...) opens Crew.
const variant = (() => { try { return desktopVariant(crewLinkIn(process.argv) ? { ...process.env, EXP_CODE_DESKTOP_VARIANT: "crew" } : process.env); } catch (error) { variantProblem = error as Error; return "classic"; } })();
// Crew keeps its own data folder, so it never shares conversations or the single-instance lock with the classic app.
const variantProfile = variantProfileName(variant);
app.setPath("userData", process.env.EXP_CODE_DESKTOP_DATA || join(app.getPath("appData"), variantProfile ?? PROFILE_NAME));
const appTitle = variant === "crew" ? "Exp Desktop Crew" : "Exp Desktop";
const ownsLock = app.requestSingleInstanceLock();
if (variant === "crew") listenForCrewLinks();
/** A login launch (or `--hidden`) keeps Crew in the tray without showing its window. */
const startHidden = variant === "crew" && launchedHidden(process.argv);
let crewShell: CrewShellWiring | null = null;
let crewAppearance: CrewAppearanceWiring | null = null;
if (!ownsLock) app.quit();
// `exp-code crew serve`: no window, the control socket only (crew/headless.ts).
let headless = false;
let window: BrowserWindow | null = null;
const htmlPreviews = new HtmlPreviews();
let service: DesktopService;
let connectors: DesktopConnectors;
/** N-614: Crew's connector call time limit in minutes, set once the roster exists. */
let connectorCallMinutes: (() => number) | null = null;
let stopConnectorHealth: () => void = () => {};
let loginController: AbortController | null = null;
let quitting = false;
/** Builds the application menu again when its words may have changed (the shell's settings changed). */
let rebuildMenu: () => void = () => {};
let savingAppearance: Promise<void> = Promise.resolve();
/** Crew's roster, once it is up (the setup import writes bots through it). */
let setupCrew: CrewRosterStore | null = null;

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
  // Crew's voice records from the microphone (audio only, in the app window, after macOS agrees);
  // every other permission stays denied.
  const microphone = (contents: Electron.WebContents | null) => variant === "crew" && !!window && contents === window.webContents;
  isolated.setPermissionRequestHandler((contents, permission, callback, details) => {
    if (microphone(contents) && audioOnly(permission, details)) { void requestMicrophone().then(callback, () => callback(false)); return; }
    callback(false);
  });
  isolated.setPermissionCheckHandler((contents, permission, _origin, details) => microphone(contents) && permission === "media" && details.mediaType !== "video" && microphoneStatus() === "granted");
  const assets: Record<string, [string, string]> = {
    "/index.html": ["index.html", "text/html"], "/app.js": [variant === "crew" ? "crew.js" : "app.js", "text/javascript"], "/app.css": ["app.css", "text/css"],
    "/diagrams.js": ["diagrams.js", "text/javascript"], "/fonts/geist.woff2": ["fonts/geist.woff2", "font/woff2"], "/fonts/geist-mono.woff2": ["fonts/geist-mono.woff2", "font/woff2"],
  };
  isolated.protocol.handle("exp-code", async (request) => {
    const url = new URL(request.url);
    // Crew's HTML previews: pages the window handed over, served under their own no-script, no-network policy.
    if (url.host === "preview") return htmlPreviews.response(request);
    // A Crew widget page (`exp-code://frame/<feature>/<id>`): its own origin, sandboxed, no network.
    const frame = variant === "crew" && url.host === "frame" ? /^\/([a-z][a-z0-9-]{0,40})\/([0-9a-f-]{36})$/.exec(url.pathname) : null;
    if (frame && request.method === "GET") {
      const page = await readFile(join(app.getPath("userData"), "crew", frame[1]!, "frames", `${frame[2]}.html`)).catch(() => null);
      if (!page) return new Response("Not found", { status: 404 });
      return new Response(new Uint8Array(page), { headers: { "content-type": "text/html; charset=utf-8", "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; font-src data:; base-uri 'none'; form-action 'none'" } });
    }
    const asset = url.host === "app" ? assets[url.pathname] : undefined;
    if (!asset || request.method !== "GET") return new Response("Not found", { status: 404 });
    return new Response(new Uint8Array(await readFile(join(__dirname, "renderer", asset[0]))), { headers: {
      "content-type": asset[1],
      // HTML previews of a reply (exp-code://preview), Crew widget pages (exp-code://frame) and, in Crew, pages the bots build (crew-app:, local-apps-electron.ts); recorded and pictured media play from blob: URLs.
      "Content-Security-Policy": `default-src 'none'; script-src 'self'; style-src 'self'; img-src data: blob:; media-src blob:; font-src 'self'; connect-src 'none'; base-uri 'none'; form-action 'none'; frame-src exp-code://preview exp-code://frame${variant === "crew" ? " crew-app:" : ""}`,
      "X-Content-Type-Options": "nosniff",
    } });
  });
  // Crew reopens where it was left, on a display that still exists.
  const bounds = variant === "crew" ? await savedWindowBounds() : {};
  const frame = variant === "crew" ? await savedWindowFrame() : {};
  window = new BrowserWindow({ width: WINDOW_SIZE.width, height: WINDOW_SIZE.height, ...bounds, ...frame, minWidth: 780, minHeight: 600, backgroundColor: windowBackground(), title: appTitle, show: false, icon: join(__dirname, "branding", "experiential.png"),
    webPreferences: { preload: join(__dirname, "preload.cjs"), session: isolated, contextIsolation: true, sandbox: true, nodeIntegration: false, webviewTag: false, spellcheck: variant === "crew" },
  });
  // The OS fits a new window to the display; a headless (test) window takes its full size on any display,
  // so the layout is the same on a small CI screen as on a desktop. A size Crew saved is kept.
  if (testWindows && bounds.width === undefined) window.setSize(WINDOW_SIZE.width, WINDOW_SIZE.height);
  window.webContents.on("will-navigate", (event) => event.preventDefault());
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.on("will-attach-webview", (event) => event.preventDefault());
  if (variant === "crew") serveLocalAppFrames(isolated, window.webContents);
  window.on("close", () => isolated.flushStorageData());
  nativeTheme.on("updated", () => {
    if (window && !window.isDestroyed()) window.setBackgroundColor(windowBackground());
  });
  crewShell?.window(window);
  crewAppearance?.window(window);
  window.once("ready-to-show", () => { markWindowReady(); if (!startHidden) window?.show(); });
  // A page process that dies reloads the window; one that keeps dying is left with a message (renderer-recovery.ts).
  const shown = window;
  const recover = rendererRecovery({
    reload: () => { if (!shown.isDestroyed()) void shown.loadURL(`${ORIGIN}/index.html`).catch(() => {}); },
    log: (message) => { runningShell()?.log.add("error", "window", message); process.stderr.write(`[renderer-gone] ${message}\n`); },
    giveUp: () => { if (!headless && !shown.isDestroyed()) void dialog.showMessageBox(shown, { type: "error", message: `${appTitle} keeps closing its window`, detail: "Restart the app. If it happens again, send the diagnostics from Settings, Help." }); },
  });
  window.webContents.on("render-process-gone", (_event, details) => { if (details.reason !== "clean-exit") recover(details.reason); });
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
  if (variantProblem) throw variantProblem;
  headless = crewHeadless(app.commandLine, variant);
  if (headless) { app.dock?.hide(); quitOnSignals(() => app.quit()); }
  if (app.commandLine.hasSwitch("no-sandbox")) throw new Error("Exp Desktop requires Chromium sandboxing. On Linux, enable unprivileged user namespaces or install the Debian package. Remove --no-sandbox from the launcher before trying again.");
  if (!["darwin", "linux"].includes(process.platform)) throw new Error("Exp Desktop supports macOS and Linux. Use a supported operating system to run the app.");
  const icon = join(__dirname, "branding", "experiential.png");
  app.dock?.setIcon(icon);
  app.setAboutPanelOptions({ applicationName: appTitle, iconPath: icon });
  const encryption: CredentialEncryption = osEncryption(safeStorage);
  const credentials = new DesktopCredentials(join(app.getPath("userData"), "login.enc"), encryption);
  const emit = (event: DesktopEvent) => {
    crewShell?.observe(event);
    if (event.type === "crew-feature" && event.feature === "shell" && event.name === "changed") rebuildMenu();
    if (window && !window.isDestroyed()) window.webContents.send("desktop:event", event);
  };
  useEnvironmentProxy();
  connectors = new DesktopConnectors({
    directory: join(app.getPath("userData"), "connectors"), encryption, open: url => shell.openExternal(url),
    clientIds: { github: process.env.EXP_CODE_GITHUB_CLIENT_ID || __CONNECTOR_CLIENT_IDS__.github, slack: process.env.EXP_CODE_SLACK_CLIENT_ID || __CONNECTOR_CLIENT_IDS__.slack },
    changed: () => emit({ type: "connectors-changed" }),
    // N-614: Crew's connector call time limit, once the roster is up (the classic app keeps each connector's default).
    callTimeoutMs: () => { const minutes = connectorCallMinutes?.(); return minutes ? minutes * 60_000 : undefined; },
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
  handle("desktop:tool-decide", (id: string, decision: ToolDecision, via?: unknown) => service.approvals.decide(id, decision, via));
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
  handle("desktop:browser-tabs", (id: unknown) => typeof id === "string" ? browser.tabs(id) : []);
  // A Crew backup restore staged in the last session swaps in before anything reads the profile.
  if (variant === "crew") await applyStagedRestore(app.getPath("userData"));
  // Bots' commands find the tools the person's terminal finds: the login shell's PATH (login-path.ts).
  if (process.platform === "darwin" || process.platform === "linux") process.env.PATH = mergePath(await readLoginPath(process.env.SHELL), process.env.PATH);
  service = new DesktopService(new ConversationStore(join(app.getPath("userData"), "conversations")), join(__dirname, "runtime", "desktop-runner.mjs"), process.env, emit, () => credentials.read(), process.execPath, browser, connectors);
  service.confinement = confinement;
  // Cloud sessions: the host holds the key and the streams; the window asks through `window.desktop.cloud`.
  const cloud = new CloudSessions({ gateway: () => service.gatewayConfig(), emit, env: process.env, log: (message) => console.warn(message),
    saveTo: async (name) => {
      const chosen = window ? await dialog.showSaveDialog(window, { defaultPath: join(app.getPath("downloads"), basename(name)) }) : null;
      return chosen && !chosen.canceled && chosen.filePath ? chosen.filePath : null;
    },
    writeFile: (path, bytes) => writeFile(path, bytes),
    reveal: (path) => { if (!headless) shell.showItemInFolder(path); },
    openExternal: (url) => shell.openExternal(url), platformUrl: platformUrl(desktopEnvironment(process.env)) });
  setCloudSessions(cloud);
  const cloudApi = cloud.api();
  for (const name of Object.keys(cloudApi) as (keyof typeof cloudApi)[]) handle(`desktop:cloud-${name}`, (...args: unknown[]) => (cloudApi[name] as (...values: unknown[]) => unknown)(...args));
  app.on("before-quit", () => cloud.dispose());
  await service.initialize();
  // "Always allow" grants are kept per conversation; in Crew a bot's conversation is the bot.
  await service.approvals.persistTo(join(app.getPath("userData"), "tool-grants.json"), variant === "crew" ? "bot" : "conversation")
    .catch((error: Error) => emit({ type: "error", message: error.message }));
  service.listen({ deleted: (id) => void service.approvals.forget(id) });
  stopConnectorHealth = connectors.startHealthChecks();
  // The classic app's follow-ups (Crew queues through its run scheduler, with the same rules).
  let followUps: FollowUps | null = null;
  if (variant !== "crew") {
    const queue = new FollowUps(join(app.getPath("userData"), "follow-ups.json"), {
      isWorking: (id) => service.isWorking(id), steer: (id, text) => service.steer(id, text),
      start: (id, text, model) => {
        if (loginController) throw new Error("Finish or cancel sign-in before sending a message.");
        // Saved like a sent message, so Retry on a queued turn rewinds before sending it again.
        return service.send(id, text, model, undefined, { rerunnable: true });
      },
      changed: (items) => emit({ type: "follow-ups", items }), report: (message) => emit({ type: "error", message }),
    });
    await queue.load();
    service.listen({ ended: (run) => queue.ended(run.conversationId, run.status), deleted: (id) => void queue.forget(id) });
    handle("desktop:follow-ups", () => queue.list());
    handle("desktop:follow-up-add", (id: string, text: string, model: string) => queue.add(id, text, model));
    handle("desktop:follow-up-remove", (id: string) => queue.remove(id));
    handle("desktop:follow-up-steer", (id: string) => queue.steer(id));
    handle("desktop:follow-up-resume", (id: string) => queue.resume(id));
    followUps = queue;
  }
  if (variant === "crew") {
    const crew = new CrewRosterStore(join(app.getPath("userData"), "crew"), {
      store: service.store,
      send: (target, prompt, model, skill, additions) => {
        if (loginController) throw new Error("Finish or cancel sign-in before sending a message.");
        const crewBotId = crewBotIdFor(crew.chatFor(target));
        return service.send(target, prompt, model, skill, crewBotId ? { ...additions, crewBotId } : additions);
      },
      deleteConversation: (id) => service.changeConversation(id, "delete"),
      connectedAccounts: () => connectors.connectedAccounts(),
      confirm: async (message, detail, action) => (await dialog.showMessageBox(window!, { type: "warning", buttons: ["Cancel", action], defaultId: 0, cancelId: 0, message, detail })).response === 1,
      copySkills: async (from, to) => {
        for (const skill of await service.skills.list(from)) {
          if (skill.scope === "chat") await service.skills.save(to, "chat", await service.skills.read(from, skill), true);
        }
      },
      // A bot's approval level may now allow requests that were waiting.
      changed: () => { service.approvals.refresh(); emit({ type: "crew-roster" }); },
      working: (id) => service.isWorking(id),
    });
    connectorCallMinutes = () => crew.settings().connectorCallMinutes;
    setupCrew = crew;
    // A roster file that does not read is moved aside; the newest readable dated copy is offered in the window.
    const crewRoot = join(app.getPath("userData"), "crew");
    let rosterRecovery = await recoverDamagedRoster(crewRoot);
    await crew.load();
    // The chat's staged attachments: a waiting message keeps its files there until it starts.
    const staging = new AttachmentStaging(join(app.getPath("userData"), "crew", "chat", "staging"));
    const runs = new CrewRuns(join(app.getPath("userData"), "crew"), crew, {
      isWorking: (id) => service.isWorking(id), stop: (id) => service.stop(id), steer: (id, text) => service.steer(id, text),
      conversation: (id) => service.store.get(id), changed: (items) => emit({ type: "crew-queue", items }),
      report: (message) => emit({ type: "error", message }),
      deliver: async (id, files) => staging.deliver(files, await service.store.workingDirectory(id), !service.store.get(id).temporary),
      discard: (files) => { for (const file of files) void staging.discard(file.id).catch(() => {}); },
    });
    await runs.load();
    crew.scheduler = runs;
    service.listen({ ended: (run) => runs.ended(run.conversationId, run.status) });
    await installBotApprovals(service.approvals, crew);
    service.listed = (conversation) => crew.chatFor(conversation.id) !== null;
    app.on("before-quit", () => { void crew.flushRemovals(); });
    handle("desktop:crew-roster", () => crew.roster());
    handle("desktop:crew-roster-recovery", () => rosterRecovery && { copy: rosterRecovery.copy });
    handle("desktop:crew-roster-recovery-answer", async (name: unknown) => {
      const offered = rosterRecovery?.copy?.name;
      rosterRecovery = null;
      if (typeof name === "string" && name === offered) { await restoreRosterCopy(crewRoot, name); await crew.load(); emit({ type: "crew-roster" }); }
      return crew.roster();
    });
    handle("desktop:crew-save-bot", (id: string | null, draft: unknown) => crew.saveBot(id, draft));
    handle("desktop:crew-duplicate-bot", (id: string) => crew.duplicateBot(id));
    handle("desktop:crew-remove-bot", (id: string) => crew.removeBot(id));
    handle("desktop:crew-save-channel", (id: string | null, draft: unknown) => crew.saveChannel(id, draft));
    handle("desktop:crew-remove-channel", (id: string) => crew.removeChannel(id));
    handle("desktop:crew-set-flags", (chat: CrewChat, flags: CrewFlags) => crew.setFlags(chat, flags));
    handle("desktop:crew-mark-read", (chat: CrewChat) => crew.markRead(chat));
    handle("desktop:crew-speakers", (id: string) => crew.speakers(id));
    handle("desktop:crew-set-connectors", (id: string, ids: unknown) => crew.setConnectors(id, ids));
    handle("desktop:crew-set-folder", (chat: CrewChat, folder: unknown) => crew.setFolder(chat, folder));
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
    // Stop all work: every Crew run now; nothing is paused, and each stopped conversation's queue waits for the next send.
    handle("desktop:crew-stop-all", async () => {
      const running = service.activeState().filter((run) => crew.chatFor(run.conversationId));
      await Promise.all(running.map((run) => service.stop(run.conversationId, CREW_STOP_ALL_GRACE_MS)));
      return running.length;
    });
    handle("desktop:crew-stop-bot", async (id: string) => {
      const bot = crew.bot(id);
      await runs.halt(bot.id);
      // Turns started before the scheduler knew of them, such as a channel turn a feature started.
      await Promise.all(crew.conversationsOf(bot).map((conversation) => service.stop(conversation)));
    });
    // The roster's own services: search, inbox, places, holds, threads, soul, check before done, keep-warm, watchdog.
    // RJ-014: keep-warm's warm summary uses the chat's own compaction, which the chat surface hands over below.
    let compactChat: ((conversationId: string) => Promise<void>) | null = null;
    const rosterServices = await startCrewServices({
      root: join(app.getPath("userData"), "crew"), crew, runs, service, emit, handle,
      compact: async (conversationId) => { if (!compactChat) throw new Error("The chat is not ready yet."); await compactChat(conversationId); },
      confirm: async (message, detail, action) => (await dialog.showMessageBox(window!, { type: "warning", buttons: ["Cancel", action], defaultId: 0, cancelId: 0, message, detail })).response === 1,
      reveal: (path) => shell.showItemInFolder(path),
      chooseFolder: async () => {
        const result = await dialog.showOpenDialog(window!, { properties: ["openDirectory", "createDirectory"] });
        const chosen = result.canceled ? null : result.filePaths[0] ?? null;
        // A place is a project folder: registered from this native picker, so a thread can start in it.
        return chosen === null ? null : (await service.store.openProject(chosen)).workspace;
      },
      gateway: async () => {
        const gateway = desktopGateway(process.env, await credentials.read());
        if (!gateway) throw new Error("Sign in with Experiential to connect to the remote gateway.");
        return gateway;
      },
      models: async () => (await service.state()).models,
    });
    crewShell = attachCrewShell({ window: () => window, service, encryption, emit });
    crewAppearance = attachCrewAppearance({ window: () => window, showWindow: () => { if (!window || window.isDestroyed()) return; if (window.isMinimized()) window.restore(); window.show(); window.focus(); } });
    // Connector apps in chat open the conversation's own connector sessions, for connectors whose apps the user turned on.
    configureChatApps({
      sessions: (selected, signal) => connectors.sessions(selected, signal),
      showsApps: async (id) => (await connectors.statuses()).some((status) => status.id === id && "showAppsInChat" in status && status.showAppsInChat === true),
    });
    // Each feature registers its own handlers (`desktop:crew-<feature>:<name>`), data folder and hooks.
    // The chat surface's actions need the service itself (steer, branches), so they join the registry here.
    const chat = conversationActions({ service, crew, runs, staging, root: join(app.getPath("userData"), "crew", "chat"),
      exposeCompact: (compact) => { compactChat = compact; },
      openExternal: async (url) => {
        if (!/^https:\/\//i.test(url)) throw new Error("Only https links open in your browser.");
        await shell.openExternal(url);
      },
      openSettings: () => emit({ type: "open-settings" }),
      workingDirectory: (id) => service.store.workingDirectory(id),
      approvals: service.approvals,
      previews: htmlPreviews,
      githubToken: () => connectors.githubToken(),
      updateBot: async (botId, patch) => {
        const bot = crew.roster().bots.find((entry) => entry.id === botId);
        if (!bot) throw new Error("This bot no longer exists.");
        const before = { role: bot.role, personality: bot.personality };
        const saved = await crew.saveBot(botId, { ...bot, ...patch });
        return { before, after: { role: saved.role, personality: saved.personality } };
      },
      restoreBot: async (botId, before) => {
        const bot = crew.roster().bots.find((entry) => entry.id === botId);
        if (!bot) throw new Error("This bot no longer exists.");
        await crew.saveBot(botId, { ...bot, ...before });
      },
      copyImage: async (png) => {
        const image = nativeImage.createFromBuffer(png);
        if (image.isEmpty()) throw new Error("This picture can't be copied.");
        await clipboard.write([new ClipboardItem({ "image/png": new Blob([new Uint8Array(image.toPNG())], { type: "image/png" }) })]);
      },
      saveFileAs: async (defaultName) => {
        const result = await dialog.showSaveDialog(window!, { title: "Save", defaultPath: join(app.getPath("downloads"), defaultName) });
        return result.canceled ? null : result.filePath ?? null;
      },
      savePath: async (defaultName) => {
        const result = await dialog.showSaveDialog(window!, { title: "Save as Markdown", defaultPath: join(app.getPath("downloads"), defaultName), filters: [{ name: "Markdown", extensions: ["md"] }] });
        return result.canceled ? null : result.filePath ?? null;
      },
      openPaths: async () => {
        const result = await dialog.showOpenDialog(window!, { title: "Attach files", properties: ["openFile", "multiSelections"] });
        return result.canceled ? [] : result.filePaths;
      },
    });
    await new CrewFeatureHost([...crewFeatures, chat], {
      root: join(app.getPath("userData"), "crew"), roster: crew, listen: (listener) => service.listen(listener), emit,
      services: {
        version: app.getVersion(), roster: crew, conversation: (id) => service.store.get(id),
        skills: {
          list: (id) => service.skills.list(id), read: (id, ref) => service.skills.read(id, ref),
          add: (id, draft) => service.skills.save(id, "chat", draft, true),
          remove: (id, name) => service.skills.remove(id, { scope: "chat", name }),
          shared: (id) => service.skills.sharedFor(id),
        },
        connectors: () => connectors.statuses(), models: async () => (await service.state()).models,
        history: (id) => service.store.history(id), activeRuns: () => service.activeState(),
        workingDirectory: (id) => service.store.workingDirectory(id),
        approvals: (id) => service.approvals.list().filter((entry) => entry.conversationId === id),
        stop: (id) => service.stop(id), listen: (listener) => service.listen(listener),
        accountUsage: () => service.accountUsage(), encryption,
        dialogs: {
          open: async ({ title, folder, filters }) => {
            const result = await dialog.showOpenDialog(window!, { title, filters, properties: folder ? ["openDirectory"] : ["openFile"] });
            return result.canceled ? null : result.filePaths[0] ?? null;
          },
          save: async ({ title, defaultName, filters }) => {
            const result = await dialog.showSaveDialog(window!, { title, defaultPath: join(app.getPath("documents"), defaultName), filters, properties: ["createDirectory", "showOverwriteConfirmation"] });
            return result.canceled ? null : result.filePath ?? null;
          },
        },
        addCustomServer: (spec, options) => connectors.addCustomServer(spec, options),
        callConnectorTool: async (id, tool, args, signal) => {
          const account = (await connectors.connectedAccounts()).find((entry) => entry.id === id);
          if (!account) throw new Error("Connect this app in Settings, Connectors first.");
          const local = new AbortController();
          const active = signal ? AbortSignal.any([signal, local.signal]) : local.signal;
          const [session] = await connectors.sessions([account], active);
          if (!session) throw new Error("This app could not be reached. Reconnect it in Settings, Connectors.");
          // The user started this action in the window, so it needs no second approval.
          try { const output = await session.call(tool, args, active, async () => true); return typeof output === "string" ? output : output.text; }
          finally { local.abort(); await session.close(); }
        },
        copyToolGrants: (from, to, provider) => service.approvals.copyGrants(from, to, provider),
        openGitHub: async (url) => {
          if (!/^https:\/\/github\.com\/[^\s]*$/.test(url)) throw new Error("Only github.com pages open from here.");
          await shell.openExternal(url);
        },
        appSkills: {
          list: async () => (await service.skills.list(null)).filter((skill) => skill.scope === "app"),
          read: (name) => service.skills.read(null, { scope: "app", name }),
          add: (draft) => service.skills.save(null, "app", draft, true),
          remove: (name) => service.skills.remove(null, { scope: "app", name }),
        },
        restart: () => { app.relaunch(); app.quit(); },
        headless,
        ask: async ({ message, detail, allow }, signal) => {
          if (headless || !window || window.isDestroyed() || quitting) return false;
          window.show();
          const result = await dialog.showMessageBox(window, { type: "question", buttons: ["Deny", allow], defaultId: 0, cancelId: 0, message, detail, ...(signal ? { signal } : {}) });
          return result.response === 1;
        },
        reloadRoster: async () => { await crew.load(); emit({ type: "crew-roster" }); },
        gateway: () => service.gatewayConfig().catch(() => null),
        skillLibrary: service.skills,
        ...rosterServices,
        // Memory recall searches one bot's conversations: its threads, and the channels it belongs to.
        search: async (query, { botId, limit = 10 }) => {
          const { hits } = await rosterServices.searchMessages(query, { limit: 100 });
          const roster = crew.roster();
          const mine = (chat: CrewChat | null) => !botId || (chat?.kind === "bot" ? chat.id === botId
            : chat?.kind === "channel" && roster.channels.some((channel) => channel.id === chat.id && (channel.leadId === botId || channel.memberIds.includes(botId))));
          return hits.filter((hit) => mine(hit.chat)).slice(0, limit).map((hit) => ({
            conversationId: hit.conversationId, turnIndex: Math.max(0, service.store.get(hit.conversationId).runs.indexOf(hit.runId)), snippet: hit.snippet,
          }));
        },
        reveal: async (path) => shell.showItemInFolder(path),
        openPath: async (path) => { const problem = await shell.openPath(path); if (problem) throw new Error(problem); },
        pickFiles: async ({ title, filters, folders, multiple }) => {
          if (!window || window.isDestroyed()) return [];
          const result = await dialog.showOpenDialog(window, { title, filters, properties: [folders ? "openDirectory" : "openFile", ...(multiple ? ["multiSelections" as const] : [])] });
          return result.canceled ? [] : result.filePaths;
        },
        pickSaveTarget: async ({ title, defaultName }) => {
          if (!window || window.isDestroyed()) return null;
          const result = await dialog.showSaveDialog(window, { title, defaultPath: join(app.getPath("documents"), defaultName), properties: ["createDirectory", "showOverwriteConfirmation"] });
          return result.canceled || !result.filePath ? null : result.filePath;
        },
        confirm: async (message, detail, action) => {
          if (headless || !window || window.isDestroyed()) return false;
          return (await dialog.showMessageBox(window, { type: "warning", buttons: ["Cancel", action], defaultId: 0, cancelId: 0, message, detail })).response === 1;
        },
        runSlots: () => service.slots(),
        isWorking: (id) => service.isWorking(id),
        turnLimit: (id) => crew.settings().turnLimits[id] ?? null,
        chiefOfStaff: () => crew.settings().chiefId,
      },
      handle: (channel, action) => handle(channel, action),
      send: (chat, prompt, skill, options) => {
        if (loginController) throw new Error("Finish or cancel sign-in before sending a message.");
        return crew.send(chat, prompt, skill, { origin: options?.handOff ? "hand-off" : "feature", ...(options?.model ? { model: options.model } : {}) });
      },
      history: (id) => service.store.history(id),
      newConversation: (project) => service.store.newConversation(project, []),
      forkConversation: (id) => service.changeConversation(id, "fork"),
      deleteConversation: (id) => service.changeConversation(id, "delete"),
      stop: (id) => service.stop(id),
      steer: (id, text) => service.steer(id, text),
      working: (id) => service.isWorking(id),
      models: () => service.knownModels(),
      localApps: (conversationId) => service.localApps(conversationId),
      stopLocalApp: (conversationId, group) => service.stopLocalApp(conversationId, group),
      transcribe: async (audio, mimeType) => {
        const gateway = desktopGateway(process.env, await credentials.read());
        if (!gateway) throw new Error("Sign in with Experiential to transcribe narration.");
        return transcribe(gateway, audio, mimeType);
      },
      // The signed-in gateway with its trace headers, or null before sign-in (features that need one say so).
      gateway: () => service.gatewayConfig().catch(() => null),
      connectorSessions: async (id, signal) => {
        const statuses = await connectors.statuses();
        const names = new Map(statuses.map((status) => [status.id, status.name]));
        const labels = new Map(statuses.flatMap((status) => (status.accounts ?? []).map((entry) => [`${status.id}/${entry.connectionId}`, entry.label] as const)));
        const opened = await Promise.all((service.store.get(id).connectors ?? []).map(async (selection) => {
          try {
            const [session] = await connectors.sessions([selection], signal);
            const label = labels.get(`${selection.id}/${selection.connectionId}`);
            return session ? [{ id: selection.id, name: names.get(selection.id) ?? selection.id, session, ...(label !== undefined ? { account: { connectionId: selection.connectionId, label } } : {}) }] : [];
          } catch { return []; }
        }));
        return opened.flat();
      },
      workspace: async (id) => {
        const conversation = service.store.get(id);
        return { path: await service.store.workingDirectory(id), private: conversation.temporary === true, updatedAt: conversation.updatedAt };
      },
      workingDirectory: (conversationId) => service.store.workingDirectory(conversationId),
    }).start();
  }
  const appearancePath = join(app.getPath("userData"), "appearance.json");
  try {
    const saved: unknown = JSON.parse(await readFile(appearancePath, "utf8"));
    if (isAppearance(saved)) nativeTheme.themeSource = saved;
  } catch {
    // A missing or unreadable preference leaves the app following the OS.
  }
  const setAppearance = async (preference: unknown) => {
    if (!isAppearance(preference)) throw new Error("Choose System, Light, or Dark.");
    const change = savingAppearance.then(async () => {
      await writeJson(appearancePath, preference);
      nativeTheme.themeSource = preference;
    });
    savingAppearance = change.catch(() => {});
    await change;
    return preference;
  };
  handle("desktop:appearance", async (preference?: unknown) => {
    if (preference === undefined) {
      await savingAppearance;
      return nativeTheme.themeSource;
    }
    return setAppearance(preference);
  });
  installSetupHost({ handle, variant, userData: app.getPath("userData"), service, connectors, crew: setupCrew, window: () => window,
    appearance: () => nativeTheme.themeSource, setAppearance, onboardingOff: process.env.EXP_CODE_DESKTOP_ONBOARDING === "off" });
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
    const about = variant === "crew" ? await readFile(join(app.getPath("userData"), "crew", "memory", "person", "ABOUT.md"), "utf8").then((text) => text.slice(0, 64_000), () => null) : null;
    const saved = await credentials.read().catch(() => null);
    const recent = service.store.savedConversations
      .filter((entry) => entry.id !== conversation?.id && !entry.archived && entry.runs.length > 0 && (folder ? !entry.temporary && entry.workspace === folder : !!entry.temporary))
      .sort((a, b) => b.updatedAt - a.updatedAt).slice(0, 3).map((entry) => ({ id: entry.id, title: entry.title }));
    return { firstName: firstNameFromAbout(about) ?? firstNameFromEmail(saved?.accountEmail), project: folder ? await projectFacts(folder) : null, recent };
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
    if (followUps) await followUps.resume(conversation.id);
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
    if (followUps) await followUps.resume(conversation.id);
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
  // Sign out keeps the bots and their work: a run already going finishes with the key it started with.
  handle("desktop:logout", async () => {
    if (loginController) throw new Error("Finish or cancel sign-in first.");
    browser.endAll();
    service.approvals.clear();
    try { await connectors.reset(); await credentials.clear(); }
    finally { cloudSessionsNow()?.reset(); emit({ type: "connectors-changed" }); emit({ type: "connection-changed" }); }
  });
  // The application menu in the window's language, built again when the language or Open at Login changes.
  let menuKey = "";
  const buildMenu = () => {
    const shellNow = runningShell();
    const locale = shellNow?.locale ?? "en";
    const login = shellNow && app.isPackaged && (process.platform === "darwin" || process.platform === "linux") ? shellNow.settings.startup.openAtLogin : null;
    const point = variant === "crew" ? pointAtSomething() : null;
    const key = `${locale}:${login}:${point !== null}`;
    if (key === menuKey) return;
    menuKey = key;
    Menu.setApplicationMenu(Menu.buildFromTemplate(appMenuTemplate({
      platform: process.platform, locale, appTitle, development: !app.isPackaged && !headless,
      ...(crewAppearance ? { crew: crewAppearance.menu() } : {}),
      ...(point ? { pointAtSomething: point } : {}),
      ...(login !== null ? { openAtLogin: { checked: login, set: (on: boolean) => void runningShell()?.changeSettings({ startup: { openAtLogin: on } }) } } : {}),
      settings: () => emit({ type: "open-settings" }),
      importSetup: () => emit({ type: "open-setup", action: "import" }),
      exportSetup: () => emit({ type: "open-setup", action: "export" }),
    })));
  };
  buildMenu();
  rebuildMenu = buildMenu;
  if (variant === "crew") onPointAtSomethingChanged(() => buildMenu());
  if (!headless) await openWindow();
  if (process.platform === "darwin" && app.isPackaged && !headless && !testWindows) void mentionLegacyBundle();
}).catch(async (error: Error) => {
  // A failed start is written to <data>/logs/startup.log; the dialog offers Try again, Open logs and Quit.
  const log = await recordStartupFailure(app.getPath("userData"), error.message);
  // A server (--crew-headless) or a test run never shows a dialog: the reason goes to stderr.
  if (headless || testWindows) { process.stderr.write(`Exp Desktop Crew could not start: ${error.message}\n`); app.exit(1); return; }
  const failure = startupFailureDialog(localeFor(app.getLocale()), appTitle, error.message);
  for (;;) {
    const choice = failure.choice((await dialog.showMessageBox(failure.options)).response);
    if (choice === "logs") { await shell.openPath(dirname(log)); continue; }
    if (choice === "retry") { app.relaunch(); app.exit(0); return; }
    app.quit(); return;
  }
});
app.on("second-instance", (_event, argv) => {
  if (crewShell?.secondInstance(argv)) return;
  window?.show(); window?.focus();
});
app.on("window-all-closed", () => app.quit());
app.on("before-quit", (event) => {
  if (quitting) return;
  event.preventDefault();
  quitting = true;
  loginController?.abort();
  stopConnectorHealth();
  void Promise.allSettled([connectors?.reset(), service?.close(), savingAppearance, closeShareControl(), closeBotApi()]).then(() => app.quit());
});
