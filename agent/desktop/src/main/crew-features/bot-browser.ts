import { mkdir, rm, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { BOT_BROWSER, IDLE_CHOICES, PAGE_SIZES, type BotBrowserApi, type BotBrowserExtension, type BrowserSettings, type PanelState, type ScreencastFrame } from "../crew/browser/api.js";
import { ImportProblem, importSiteCookies, listSources, pickedKind, type PickedFolder } from "../crew/browser/cookie-import.js";
import { parseProxy } from "../crew/browser/egress.js";
import { installChromium } from "../crew/browser/engine.js";
import { StepEvidence } from "../crew/browser/evidence.js";
import { EXTENSION_ID, extensionPageUrl, installedExtensions, isExtensionPage, mergeRunning } from "../crew/browser/extensions.js";
import { fetchImage, imageAt, imageName, savedName, toPng } from "../crew/browser/image.js";
import { cardId } from "../crew/browser/page-hooks.js";
import { NativePanes } from "../crew/browser/pane.js";
import { PipWindows, type PipAction } from "../crew/browser/pip.js";
import { BrowserFleet, DEFAULT_SETTINGS, sweepLeftovers } from "../crew/browser/fleet.js";
import { electronBrowserPlatform, type BrowserPlatform } from "../crew/browser/platform.js";
import { extensionOf, isProfileChoice, migrateExtension, ProfileStore } from "../crew/browser/profiles.js";
import { uniquePath, type Launcher } from "../crew/browser/session.js";
import { addressToUrl } from "../crew/browser/snapshot.js";
import { groupCookies, parseSite, siteDomainPattern } from "../crew/browser/sites.js";
import { fillLoginTool } from "../crew/browser/fill-login.js";
import { browserTools, pictureViewer } from "../crew/browser/tools.js";
import { isFrameId, type FrameRecord } from "../crew/computer/frames.js";
import { runningShell } from "./shell/index.js";
import { defineCrewFeature, type CrewFeature, type CrewFeatureContext } from "./types.js";

export interface BotBrowserOptions {
  platform?: () => Promise<BrowserPlatform>;
  launch?: Launcher;
  env?: NodeJS.ProcessEnv;
  settleMs?: number;
}

const instructions = (folder: string) => [
  "You have your own web browser (the built-in browser). The user can watch it live in your Browser tab and take control at any time.",
  "For websites use the browser_ tools, not host_browser: browser_open a page, read its outline with element refs, then act by ref. Prefer browser_snapshot and browser_read; use browser_screenshot when the layout matters.",
  "Never type passwords, codes or card numbers, and never pay or place orders: call browser_request_sign_in so the user does it, then continue.",
  "When a tool says the user had the browser, take a new snapshot before acting. You may have up to 8 tabs open.",
  `Downloads are saved in ${folder}; to upload a file, put it in that folder first.`,
].join(" ");

/** A per-bot built-in browser: a local Chromium per profile, its live panel, and the bots' browser tools. */
export function createBotBrowserFeature(options: BotBrowserOptions = {}): CrewFeature {
  let context: CrewFeatureContext | null = null;
  let platform: BrowserPlatform | null = null;
  let settings: BrowserSettings = { ...DEFAULT_SETTINGS };
  let profiles: ProfileStore | null = null;
  let fleet: BrowserFleet | null = null;
  let evidence: StepEvidence | null = null;
  let installing: Promise<void> | null = null;
  const running = new Map<string, number>();
  let pips: PipWindows | null = null;
  let panes: NativePanes | null = null;
  /** The browser each floating window keeps watching, by bot. */
  const pipWatch = new Map<string, string>();
  /** Folders the user picked to import sign-ins from, by source id. */
  const picked = new Map<string, PickedFolder>();

  const need = () => {
    if (!context || !platform || !profiles || !fleet || !evidence) throw new Error("The built-in browser is still starting.");
    return { ctx: context, os: platform, profiles, fleet, evidence };
  };
  const overview = async () => { const { fleet: all } = need(); await all.refreshEngine(); return all.overview(); };
  const announce = async () => { context?.emit("overview", await overview()); };
  const conversationOf = (ctx: CrewFeatureContext, id: unknown): string => {
    if (typeof id !== "string" || !ctx.chatFor(id)) throw new Error("This chat no longer exists.");
    return id;
  };
  /** The chat a page pick is for, and the line that tells its bot which part of which picture. */
  async function pointNote(ctx: CrewFeatureContext, chat: unknown, frameId: unknown, region: unknown): Promise<{ target: { kind: "bot" | "channel"; id: string }; note: string }> {
    const target = (chat && typeof chat === "object" ? chat : {}) as { kind?: unknown; id?: unknown };
    const record = target.kind === "bot" ? ctx.roster().bots.find((bot) => bot.id === target.id) : target.kind === "channel" ? ctx.roster().channels.find((channel) => channel.id === target.id) : undefined;
    if (!record) throw new Error("This chat no longer exists.");
    const frame = isFrameId(frameId) ? await need().evidence.frames.find(record.conversationId, frameId) : null;
    if (!frame) throw new Error("Capture the page again, then point.");
    const area = region && typeof region === "object" ? region as { x: number; y: number; width: number; height: number } : null;
    const where = area && [area.x, area.y, area.width, area.height].every((value) => typeof value === "number" && Number.isFinite(value) && value >= 0)
      ? area.width < 4 && area.height < 4 ? `the spot at ${Math.round(area.x)},${Math.round(area.y)}` : `the area from ${Math.round(area.x)},${Math.round(area.y)} to ${Math.round(area.x + area.width)},${Math.round(area.y + area.height)}`
      : "the whole page";
    return { target: { kind: target.kind as "bot" | "channel", id: record.id }, note: `(I pointed at ${where} of browser picture ${frame.id}, ${frame.width}×${frame.height} CSS pixels. See it with browser_view_picture.)` };
  }
  const botRunning = (botId: string) => (running.get(botId) ?? 0) > 0;
  /** A user command: refused as stale while a bot acts; otherwise it takes the browser for a moment. */
  async function command(botId: unknown, work: (session: ReturnType<BrowserFleet["session"]>) => Promise<unknown>, explicit = false): Promise<"ok" | "stale"> {
    const session = need().fleet.session(botId);
    if (session.control.botBusy && !session.control.userHolds) return "stale";
    if (!session.control.userHolds) await session.control.take(explicit ? "kept" : "soft");
    session.control.touch();
    await session.start();
    await work(session);
    return "ok";
  }
  const checkedText = (value: unknown, limit: number) => {
    if (typeof value !== "string" || !value) throw new Error("Type something first.");
    if (value.length > limit) throw new Error(`Keep it under ${limit} characters.`);
    return value;
  };
  const fillSize = (value: unknown) => value && typeof value === "object" && typeof (value as { width?: unknown }).width === "number" && typeof (value as { height?: unknown }).height === "number"
    ? value as { width: number; height: number } : undefined;

  /** What a floating window's buttons and input do: the same as the panel's. */
  async function pipAction(botId: string, action: PipAction): Promise<void> {
    const session = need().fleet.session(botId);
    switch (action.type) {
      case "take": await session.control.take("kept"); return;
      case "handBack": session.control.handBack(); return;
      case "input":
        // Input reaches the page only while the user holds the browser.
        if (!session.control.userHolds) return;
        session.control.touch();
        await session.input(action.event);
        return;
      case "close": {
        pips?.close(botId);
        if (!pipWatch.has(botId)) return;
        pipWatch.delete(botId);
        await session.watch(false);
        return;
      }
    }
  }
  const finite = (value: unknown, low: number, high: number) => typeof value === "number" && Number.isFinite(value) && value >= low && value <= high;
  const imageSource = (value: unknown) => {
    if (typeof value !== "string" || value.length > 30 * 1024 * 1024 || !/^(https?|data|blob):/i.test(value)) throw new Error("This image could not be read.");
    return value;
  };

  return defineCrewFeature<BotBrowserApi>({
    id: BOT_BROWSER,
    title: "Browser",
    migrateExtension: (value, kind) => kind === "bot" ? migrateExtension(value) : undefined,
    async onReady(ctx) {
      context = ctx;
      platform = await (options.platform ?? electronBrowserPlatform)();
      settings = { ...DEFAULT_SETTINGS, ...await ctx.readJson<Partial<BrowserSettings>>("settings.json", {}) };
      profiles = new ProfileStore(ctx.dataDir, () => ctx.readJson("profiles.json", null), (value) => ctx.writeJson("profiles.json", value));
      await profiles.load();
      evidence = new StepEvidence(join(ctx.dataDir, "steps"));
      const os = platform;
      fleet = new BrowserFleet({
        dataDir: ctx.dataDir, profiles, settings: () => settings, language: () => os.locale(), roster: () => ctx.roster(), env: options.env ?? process.env,
        ...(options.launch ? { launch: options.launch } : {}),
        emit: (name, payload) => {
          ctx.emit(name, payload);
          if (name === "frame") pips?.frame(payload as ScreencastFrame);
          if (name === "panel") { pips?.state(payload as PanelState); void panes?.follow((payload as PanelState).key).catch(() => {}); }
        },
        saveProcesses: (list) => ctx.writeJson("processes.json", list),
      });
      await sweepLeftovers(await ctx.readJson<{ pid: number; folder: string }[]>("processes.json", []));
      // Temporary browsers keep nothing between runs of the app.
      await rm(join(ctx.dataDir, "temporary"), { recursive: true, force: true });
      await ctx.writeJson("processes.json", []);
      await fleet.refreshEngine();
      fleet.startSweeping();
      if (os.pip) pips = new PipWindows(os.pip, { act: pipAction, changed: (bots) => ctx.emit("pip", bots) });
      if (os.pane) panes = new NativePanes(os.pane, (state) => ctx.emit("pane", state));
    },
    instructions(plan) {
      if (!fleet || !settings.enabled) return undefined;
      const extension = extensionOf(plan.speaker);
      return extension.enabled && extension.profile !== "chrome" ? instructions(fleet.folderOf(plan.speaker.id)) : undefined;
    },
    tools(plan) {
      if (!fleet || !evidence || !settings.enabled) return [];
      const extension = extensionOf(plan.speaker);
      if (!extension.enabled || extension.profile === "chrome") return [];
      const all = fleet;
      const store = evidence;
      const folder = all.folderOf(plan.speaker.id);
      const deps = {
        session: async () => { await mkdir(folder, { recursive: true, mode: 0o700 }); return all.acting(plan.speaker.id); },
        folder, evidence: store,
        stepped: (record: FrameRecord) => context?.emit("step", record),
        secretCooldown: () => { const key = all.keyOf(plan.speaker); return key ? all.inCooldown(key) : false; },
        recordSteps: extension.recordSteps !== false,
        ...(options.settleMs !== undefined ? { settleMs: options.settleMs } : {}),
      };
      // Saved logins live in the shell's vault; without the shell (another window) there is nothing to fill.
      const logins = runningShell()?.logins;
      const known = logins ? { savedLogin: async (host: string) => (await logins.matching(host)).length > 0 } : {};
      return [...browserTools(plan, { ...deps, ...known }), pictureViewer(plan, store.frames),
        ...(logins ? [fillLoginTool(plan, { ...deps, logins, secretTyped: () => { const key = all.keyOf(plan.speaker); if (key) all.secretTyped(key); } })] : [])];
    },
    onRunStart(run) { if (run.chat.kind === "bot") running.set(run.chat.id, (running.get(run.chat.id) ?? 0) + 1); },
    onRunEnd(run) { if (run.chat.kind === "bot") running.set(run.chat.id, Math.max(0, (running.get(run.chat.id) ?? 1) - 1)); },
    async onConversationDeleted(conversationId) { await evidence?.remove(conversationId).catch(() => {}); },
    async onRemoved(kind, record) {
      if (kind !== "bot" || !fleet || !profiles) return;
      pips?.close(record.id);
      pipWatch.delete(record.id);
      for (const key of [`bot-${record.id}`, `tmp-${record.id}`]) {
        await panes?.close(key);
        await fleet.forget(key);
        await profiles.erase(key);
      }
    },
    handlers: {
      overview: () => overview(),
      async setSettings(ctx, change) {
        if (!change || typeof change !== "object") throw new Error("Invalid settings.");
        const input = change as Record<string, unknown>;
        const next = { ...settings };
        if (input.enabled !== undefined) { if (typeof input.enabled !== "boolean") throw new Error("Invalid settings."); next.enabled = input.enabled; }
        if (input.allowLocal !== undefined) { if (typeof input.allowLocal !== "boolean") throw new Error("Invalid settings."); next.allowLocal = input.allowLocal; }
        if (input.idleMinutes !== undefined) {
          if (!IDLE_CHOICES.includes(input.idleMinutes as (typeof IDLE_CHOICES)[number])) throw new Error("Choose how long an unused browser stays open.");
          next.idleMinutes = input.idleMinutes as number;
        }
        if (input.nativePages !== undefined) { if (typeof input.nativePages !== "boolean") throw new Error("Invalid settings."); next.nativePages = input.nativePages; }
        if (input.proxy !== undefined) next.proxy = input.proxy === null || input.proxy === "" ? null : parseProxy(String(input.proxy));
        await ctx.writeJson("settings.json", next);
        const restart = next.proxy !== settings.proxy || next.enabled !== settings.enabled;
        settings = next;
        // A proxy is a launch option: running browsers close and pick it up when they start again.
        if (restart) await need().fleet.closeAll();
        if (!next.nativePages || !next.enabled) await panes?.closeAll();
        if (!next.enabled) { pips?.closeAll(); pipWatch.clear(); }
        await announce();
        return overview();
      },
      async install() {
        const { fleet: all } = need();
        if (all.engine.state === "ready") return overview();
        installing ??= (async () => {
          all.engine = { state: "installing" };
          await announce();
          try { await installChromium(AbortSignal.timeout(15 * 60_000)); all.engine = { state: "missing" }; }
          catch (error) { all.engine = { state: "incomplete", problem: (error as Error).message }; }
        })().finally(() => { installing = null; });
        await installing;
        if (all.engine.state !== "incomplete") await all.refreshEngine();
        await announce();
        return all.overview();
      },
      async setBot(ctx, botId, change) {
        const { fleet: all } = need();
        const bot = all.bot(botId);
        if (!change || typeof change !== "object") throw new Error("Invalid change.");
        const input = change as Partial<BotBrowserExtension>;
        const current = extensionOf(bot);
        const next: BotBrowserExtension = { ...current };
        if (input.enabled !== undefined) { if (typeof input.enabled !== "boolean") throw new Error("Invalid change."); next.enabled = input.enabled; }
        if (input.extensions !== undefined) { if (typeof input.extensions !== "boolean") throw new Error("Invalid change."); if (input.extensions) next.extensions = true; else delete next.extensions; }
        const steps = (change as { recordSteps?: unknown }).recordSteps;
        if (steps !== undefined) { if (typeof steps !== "boolean") throw new Error("Invalid change."); if (steps) delete next.recordSteps; else next.recordSteps = false; }
        if (input.profile !== undefined) {
          if (!isProfileChoice(input.profile) || (input.profile.startsWith("p-") && !need().profiles.find(input.profile))) throw new Error("Choose a browser profile.");
          if (input.profile !== current.profile && botRunning(bot.id)) throw new Error("Stop this bot's turn before switching browser profiles.");
          next.profile = input.profile;
        }
        const before = all.keyOf(bot);
        await ctx.setExtension({ kind: "bot", id: bot.id }, next);
        // A temporary browser nobody uses any longer is closed and erased.
        if (before?.startsWith("tmp-") && (before !== all.keyOf(all.bot(bot.id)) || !next.enabled)) await all.close(before);
        await announce();
        return all.target(bot.id);
      },
      createProfile: async (_ctx, name) => { const profile = await need().profiles.create(name); await announce(); return profile; },
      renameProfile: async (_ctx, id, name) => { await need().profiles.rename(id, name); await announce(); },
      async deleteProfile(ctx, id) {
        const { profiles: store, fleet: all } = need();
        if (typeof id !== "string" || !store.find(id)) throw new Error("This profile no longer exists.");
        const users = ctx.roster().bots.filter((bot) => extensionOf(bot).profile === id);
        const busy = users.filter((bot) => botRunning(bot.id)).map((bot) => bot.name);
        if (busy.length) throw new Error(`${busy.join(", ")} ${busy.length === 1 ? "is" : "are"} still running. Stop ${busy.length === 1 ? "it" : "them"} first.`);
        for (const bot of users) await ctx.setExtension({ kind: "bot", id: bot.id }, { ...extensionOf(bot), profile: "own" } satisfies BotBrowserExtension);
        await all.forget(id);
        await store.remove(id);
        await announce();
      },
      target: async (_ctx, botId) => need().fleet.target(botId),
      async open(_ctx, botId) {
        const session = need().fleet.session(botId);
        await session.start();
        return session.state();
      },
      async watch(_ctx, botId, on, fill) {
        const { fleet: all } = need();
        if (!all.target(botId).enabled) return null;
        const session = all.session(botId);
        const size = fillSize(fill);
        await session.watch(on === true, size);
        // The first look starts the browser; one that closed for being unused waits for "Open it again".
        if (on === true && session.status === "stopped") await session.start().catch(() => {});
        return session.state();
      },
      async take(_ctx, botId) { const session = need().fleet.session(botId); await session.control.take("kept"); },
      handBack: async (_ctx, botId) => { need().fleet.session(botId).control.handBack(); },
      declineRequest: async (_ctx, botId, id) => { if (typeof id === "string") need().fleet.session(botId).control.decline(id); },
      async input(_ctx, botId, event) {
        if (!event || typeof event !== "object" || typeof (event as { type?: unknown }).type !== "string") throw new Error("Invalid input.");
        const value = event as Parameters<ReturnType<BrowserFleet["session"]>["input"]>[0];
        if ((value.type === "keydown" || value.type === "keyup") && (typeof value.key !== "string" || value.key.length > 32)) throw new Error("Invalid key.");
        if (value.type === "text" && (typeof value.text !== "string" || value.text.length > 10_000)) throw new Error("Invalid text.");
        if ("x" in value && (typeof value.x !== "number" || typeof value.y !== "number")) throw new Error("Invalid point.");
        return command(botId, (session) => session.input(value));
      },
      address: (_ctx, botId, text) => command(botId, async (session) => {
        const url = addressToUrl(checkedText(text, 8192));
        const page = session.active ?? await session.newPage(null);
        await page.goto(url, { waitUntil: "commit", timeout: 20_000 }).catch(() => {});
      }),
      history: (_ctx, botId, action) => command(botId, async (session) => {
        const page = session.active;
        if (!page) return;
        const options = { waitUntil: "commit" as const, timeout: 20_000 };
        if (action === "back") await page.goBack(options).catch(() => {});
        else if (action === "forward") await page.goForward(options).catch(() => {});
        else if (action === "reload") await page.reload(options).catch(() => {});
        else if (action === "stop") await page.evaluate(() => window.stop()).catch(() => {});
        else throw new Error("Unknown action.");
      }),
      newTab: (_ctx, botId) => command(botId, async (session) => { await session.newPage(null); }),
      selectTab: (_ctx, botId, tabId) => command(botId, async (session) => {
        const page = typeof tabId === "string" ? session.pageById(tabId) : undefined;
        if (!page) throw new Error("This tab closed.");
        session.select(page);
      }),
      closeTab: (_ctx, botId, tabId) => command(botId, async (session) => {
        const page = typeof tabId === "string" ? session.pageById(tabId) : undefined;
        if (page) await session.closePage(page);
      }),
      async setSize(_ctx, botId, size, fill) {
        if (!PAGE_SIZES.some((entry) => entry.id === size)) throw new Error("Choose a page size.");
        await need().fleet.session(botId).setSize(size as (typeof PAGE_SIZES)[number]["id"], fillSize(fill));
      },
      async setZoom(_ctx, botId, zoom) {
        const session = need().fleet.session(botId);
        if (!session.control.userHolds) throw new Error("Take control to zoom the page.");
        await session.setZoom(Number(zoom));
      },
      typeText: (_ctx, botId, text) => command(botId, async (session) => { await session.active?.keyboard.insertText(checkedText(text, 100_000)); }),
      typeSecret: (_ctx, botId, secret) => command(botId, async (session) => {
        // Goes only to the page: never logged, saved, or put in a transcript.
        await session.active?.keyboard.insertText(checkedText(secret, 1000));
        need().fleet.secretTyped(session.key);
      }),
      async answer(_ctx, botId, cardId, answer) {
        const session = need().fleet.session(botId);
        const card = typeof cardId === "string" ? session.findCard(cardId) : undefined;
        if (!card) return;
        const reply = (answer && typeof answer === "object" ? answer : {}) as { accept?: unknown; text?: unknown; values?: unknown; username?: unknown; password?: unknown };
        switch (card.kind) {
          case "dialog": await session.answerDialog(card.id, reply.accept === true, typeof reply.text === "string" ? reply.text.slice(0, 4000) : undefined); return;
          case "select": await session.answerSelect(card.id, Array.isArray(reply.values) ? reply.values.filter((value): value is string => typeof value === "string") : null); return;
          case "auth": await session.answerAuth(card.id, reply.accept === true && typeof reply.username === "string" ? reply.username : null, reply.accept === true && typeof reply.password === "string" ? reply.password : null); return;
          case "file": await session.answerFiles(card.id, []); return;
          default: session.dropCard(card.id);
        }
      },
      async chooseFiles(_ctx, botId, cardId) {
        const session = need().fleet.session(botId);
        const card = typeof cardId === "string" ? session.findCard(cardId) : undefined;
        if (card?.kind !== "file") throw new Error("The page no longer asks for a file.");
        await session.answerFiles(card.id, await need().os.openFiles(card.multiple));
      },
      async reconnect(_ctx, botId) {
        const session = need().fleet.session(botId);
        if (session.status === "crashed" || session.status === "asleep") await session.start();
        session.emit();
        return session.state();
      },
      async restart(_ctx, botId) {
        const session = need().fleet.session(botId);
        await session.close();
        await session.start();
        return session.state();
      },
      async sites(_ctx, botId) {
        const { fleet: all, profiles: store } = need();
        const session = all.session(botId);
        const browser = await session.start();
        const cookies = await browser.cookies().catch(() => { throw new Error("Couldn't read this browser's sign-ins. Restart the browser and try again."); });
        return { sites: groupCookies(cookies, store.sitesVisited(session.key)), sharedWith: all.target(botId).sharedWith };
      },
      async signOut(_ctx, botId, site) {
        const { fleet: all, profiles: store } = need();
        const session = all.session(botId);
        const browser = await session.start();
        if (site === null) await browser.clearCookies();
        else if (typeof site === "string" && site) {
          await browser.clearCookies({ domain: siteDomainPattern(site) });
          const page = session.active;
          if (page) {
            const cdp = await browser.newCDPSession(page).catch(() => null);
            for (const origin of [`https://${site}`, `https://www.${site}`, `http://${site}`]) {
              await cdp?.send("Storage.clearDataForOrigin", { origin, storageTypes: "local_storage,indexeddb,cache_storage,service_workers,websql" }).catch(() => {});
            }
            await cdp?.detach().catch(() => {});
          }
        }
        store.forget(session.key, typeof site === "string" ? site : null);
        const cookies = await browser.cookies();
        return { sites: groupCookies(cookies, store.sitesVisited(session.key)), sharedWith: all.target(botId).sharedWith };
      },
      importSources: () => listSources({ picked }),
      async pickImportFolder() {
        const folder = await need().os.openFolder("Choose a Firefox profile, or the folder with Safari's cookies");
        if (!folder) return null;
        const kind = await pickedKind(folder);
        if (!kind) throw new Error("That folder has no Firefox or Safari cookies. Choose a Firefox profile folder, which holds cookies.sqlite.");
        const id = [...picked].find(([, entry]) => entry.folder === folder)?.[0] ?? `pick:${picked.size + 1}`;
        picked.set(id, kind);
        return { id, browser: kind.kind === "firefox" ? "Firefox" : "Safari", profile: basename(folder) };
      },
      async importSignIn(_ctx, botId, sourceId, siteText) {
        const site = typeof siteText === "string" ? parseSite(siteText) : null;
        if (!site) return { ok: false, reason: "notASite", message: "Enter a site, such as example.com." };
        try {
          const cookies = await importSiteCookies(String(sourceId), site, { picked });
          const { fleet: all, profiles: store } = need();
          let browser;
          try { browser = await all.session(botId).start(); } catch { return { ok: false, reason: "noDestination", message: "The bot's browser could not start." }; }
          await browser.addCookies(cookies);
          store.visited(all.session(botId).key, site);
          return { ok: true, count: cookies.length, site };
        } catch (error) {
          if (error instanceof ImportProblem) return { ok: false, reason: error.reason, message: error.message };
          return { ok: false, reason: "unreadable", message: (error as Error).message };
        }
      },
      async openFolder(_ctx, botId) {
        const folder = need().fleet.folderOf(need().fleet.bot(botId).id);
        await mkdir(folder, { recursive: true, mode: 0o700 });
        await need().os.openPath(folder);
      },
      steps: async (ctx, conversationId) => need().evidence.frames.list(conversationOf(ctx, conversationId)),
      async step(ctx, conversationId, id) {
        const store = need().evidence.frames;
        const record = isFrameId(id) ? await store.find(conversationOf(ctx, conversationId), id) : null;
        if (!record) throw new Error("This picture is no longer saved.");
        return store.dataUrl(record);
      },
      async exportSteps(ctx, conversationId) {
        const id = conversationOf(ctx, conversationId);
        const path = await need().os.saveFile(`browser-steps-${new Date().toISOString().slice(0, 10)}.tar`);
        if (!path) return null;
        await need().evidence.exportTar(id, path);
        return path;
      },
      async pointCapture(_ctx, botId) {
        const { fleet: all, evidence: store } = need();
        const bot = all.bot(botId);
        const session = all.session(bot.id);
        const page = session.active;
        if (!page || session.status !== "running") throw new Error("Open the browser first.");
        const data = await page.screenshot({ type: "jpeg", quality: 80, scale: "css", timeout: 8000 });
        const size = page.viewportSize() ?? { width: 1280, height: 800 };
        const { record } = await store.frames.add(bot.conversationId, null, { data, mimeType: "image/jpeg", ...size }, "The part of the page you pointed at");
        return { ...record, dataUrl: await store.frames.dataUrl(record) };
      },
      async ask(ctx, chat, frameId, region, question) {
        if (typeof question !== "string" || !question.trim() || question.length > 4000) throw new Error("Write a question about what you pointed at.");
        const { target, note } = await pointNote(ctx, chat, frameId, region);
        await ctx.send(target, `${question.trim()}\n\n${note}`);
      },
      pointNote: async (ctx, chat, frameId, region) => (await pointNote(ctx, chat, frameId, region)).note,
      async drawingNote(ctx, chat, frameId, png) {
        // The person's drawing over a picture of the page: saved as its own picture the bot can view.
        const { target } = await pointNote(ctx, chat, frameId, null);
        const record = target.kind === "bot" ? ctx.roster().bots.find((bot) => bot.id === target.id) : ctx.roster().channels.find((channel) => channel.id === target.id);
        const frame = isFrameId(frameId) ? await need().evidence.frames.find(record!.conversationId, frameId) : null;
        if (typeof png !== "string" || png.length > 12_000_000 || !frame) throw new Error("The drawing could not be read. Draw again.");
        const data = Buffer.from(png, "base64");
        if (data.subarray(1, 4).toString("ascii") !== "PNG") throw new Error("The drawing could not be read. Draw again.");
        const { record: drawing } = await need().evidence.frames.add(record!.conversationId, null, { data, mimeType: "image/png", width: frame.width, height: frame.height }, "Your drawing over the page");
        return `(I drew over browser picture ${frame.id}: my drawing is picture ${drawing.id}, ${frame.width}×${frame.height} CSS pixels. See it with browser_view_picture.)`;
      },
      async pip(_ctx, botId, open) {
        const { fleet: all } = need();
        const bot = all.bot(botId);
        if (open !== true) { await pipAction(bot.id, { type: "close" }); return pips?.bots() ?? []; }
        if (!pips) throw new Error("Picture in picture is unavailable here.");
        if (!all.target(bot.id).enabled) throw new Error(`Turn on ${bot.name}'s browser first.`);
        const session = all.session(bot.id);
        if (!pipWatch.has(bot.id)) { pipWatch.set(bot.id, session.key); await session.watch(true); }
        try {
          if (session.status === "stopped") await session.start().catch(() => {});
          await pips.show(bot.id, session.key, `${bot.name}'s browser`, session.state());
          if (session.latest) pips.frame(session.latest);
        } catch (error) { await pipAction(bot.id, { type: "close" }); throw error; }
        return pips.bots();
      },
      pipOpen: async () => pips?.bots() ?? [],
      async pane(_ctx, botId, bounds) {
        const { fleet: all } = need();
        const session = all.session(botId);
        if (bounds === null || bounds === undefined) return panes?.hide(session.key) ?? null;
        if (!panes) throw new Error("Native pages are unavailable here.");
        if (!settings.nativePages) throw new Error("Turn on Show pages natively in Settings, under Browser.");
        const box = bounds as Record<string, unknown>;
        if (!finite(box.x, -10_000, 10_000) || !finite(box.y, -10_000, 10_000) || !finite(box.width, 0, 10_000) || !finite(box.height, 0, 10_000)) throw new Error("Invalid bounds.");
        const id = all.bot(botId).id;
        return panes.place(session.key, { x: box.x as number, y: box.y as number, width: box.width as number, height: box.height as number }, {
          url: () => session.activeUrl(),
          cookies: async (url) => session.context ? session.context.cookies(url) : [],
          egress: session.egress,
          navigate: (url) => void command(id, async (current) => {
            const page = current.active ?? await current.newPage(null);
            await page.goto(url, { waitUntil: "commit", timeout: 20_000 }).catch(() => {});
          }).catch(() => {}),
        });
      },
      async extensions(_ctx, botId) {
        const { fleet: all, profiles: store } = need();
        const session = all.session(botId);
        const context = session.context;
        const live = context ? [...context.serviceWorkers().map((worker) => worker.url()), ...context.backgroundPages().map((page) => page.url()), ...session.pages().map((page) => page.url())] : [];
        return mergeRunning(await installedExtensions(store.folder(session.key)), live);
      },
      openExtension: async (_ctx, botId, id, path) => {
        if (typeof id !== "string" || !EXTENSION_ID.test(id) || !isExtensionPage(path)) throw new Error("This extension page can't be opened.");
        return command(botId, async (session) => {
          const page = await session.newPage(null);
          await page.goto(extensionPageUrl(id, path), { waitUntil: "commit", timeout: 20_000 }).catch(() => {});
        });
      },
      async imageAt(_ctx, botId, x, y) {
        if (!finite(x, 0, 10_000) || !finite(y, 0, 10_000)) throw new Error("Invalid point.");
        const session = need().fleet.session(botId);
        const cdp = session.active ? session.cdpOf(session.active) : undefined;
        return cdp ? imageAt(cdp, x as number, y as number) : null;
      },
      async image(_ctx, botId, srcValue, action) {
        const { fleet: all, os } = need();
        const bot = all.bot(botId);
        const src = imageSource(srcValue);
        if (action === "open") {
          await command(bot.id, async (session) => { const page = await session.newPage(null); await page.goto(src, { waitUntil: "commit", timeout: 20_000 }).catch(() => {}); });
          return null;
        }
        if (action !== "copy" && action !== "save") throw new Error("Unknown action.");
        const session = all.session(bot.id);
        const context = session.context;
        if (!context) throw new Error("Open the browser first.");
        const image = await fetchImage(src, context.request, session.active, session.egress);
        if (action === "copy") {
          const direct = /^image\/(png|jpeg)$/i.test(image.mimeType) && await os.copyImage(image.data);
          if (!direct) {
            if (!session.active) throw new Error("Open the browser first.");
            if (!await os.copyImage(await toPng(session.active, image))) throw new Error("This image's format can't be copied. Save it instead.");
          }
          return null;
        }
        const folder = all.folderOf(bot.id);
        await mkdir(folder, { recursive: true, mode: 0o700 });
        const path = await uniquePath(folder, savedName(imageName(src), image.mimeType));
        await writeFile(path, image.data, { mode: 0o600 });
        session.notice({ kind: "download", id: cardId(), name: basename(path), path });
        return path;
      },
    },
  });
}

export const botBrowser = createBotBrowserFeature();
export type { PanelState };
