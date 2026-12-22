import { mkdir, readlink } from "node:fs/promises";
import { basename, join } from "node:path";
import type { BrowserContext, CDPSession, Page } from "playwright-core";
import { MAX_BOT_TABS, PAGE_SIZES, ZOOM_LEVELS, type BrowserCard, type BrowserInput, type BrowserSettings, type CursorMark, type EngineState, type PageSize, type PanelState, type ScreencastFrame, type TabView } from "./api.js";
import { BrowserControl } from "./control.js";
import { blockMessage, type EgressGate } from "./egress.js";
import { basicRealm, cardId, chooseOptions, emptyCards, installPageScript, PageHealth, selectAt } from "./page-hooks.js";
import { siteOf } from "./sites.js";

/** Launches a persistent browser profile. Injected so tests can count launches. */
export type Launcher = (folder: string, options: Record<string, unknown>) => Promise<BrowserContext>;
export const playwrightLauncher: Launcher = async (folder, options) => (await import("playwright-core")).chromium.launchPersistentContext(folder, options);

export interface SessionDeps {
  key: string;
  folder: string;
  engine(): Promise<EngineState>;
  settings(): BrowserSettings;
  /** Whether extensions in the profile may run: every bot using it opted in. */
  extensions(): boolean;
  language: string;
  egress: EgressGate;
  launch: Launcher;
  /** Where downloads are saved: the folder of the bot using the browser. */
  downloads(): string;
  visited(site: string): void;
  changed(state: PanelState): void;
  frame(frame: ScreencastFrame): void;
  cursor(mark: CursorMark): void;
  /** The browser process started (its pid) or ended (null). */
  process(pid: number | null): void;
}

interface Tab { id: string; byBot: boolean; title: string; loading: boolean; cdp?: CDPSession }
const DEFAULT_VIEWPORT = { width: 1280, height: 800 };
const FRAME_INTERVAL_MS = 66;

/** Launch flags: a real Chrome identity (no automation banner, no "HeadlessChrome"), the user's language. A bot's profile never uses the computer's keychain (mock keychain, basic password store). */
export function launchOptions(engine: Extract<EngineState, { state: "ready" }>, settings: BrowserSettings, language: string, extensions = false): Record<string, unknown> {
  return {
    executablePath: engine.path, headless: true, viewport: DEFAULT_VIEWPORT, locale: language, acceptDownloads: true,
    args: ["--disable-blink-features=AutomationControlled", `--lang=${language}`, "--no-first-run", "--no-default-browser-check", "--disable-features=Translate,MediaRouter", "--password-store=basic", "--use-mock-keychain"],
    // Extensions in the profile run only when the bots using it turned them on (their pages open from the Extensions menu).
    ignoreDefaultArgs: extensions ? ["--enable-automation", "--disable-extensions"] : ["--enable-automation"],
    ...(settings.proxy ? { proxy: { server: settings.proxy, bypass: "<-loopback>" } } : {}),
  };
}

/** One built-in browser (one profile): its pages, the live view, the user's input and the page's cards. */
export class BrowserSession {
  readonly control: BrowserControl;
  readonly health = new PageHealth();
  status: PanelState["status"] = "stopped";
  problem: string | undefined;
  context: BrowserContext | null = null;
  private starting: Promise<BrowserContext> | null = null;
  private tabs = new Map<Page, Tab>();
  private nextTab = 1;
  active: Page | null = null;
  private botPages = new Map<string, Page>();
  private cards: BrowserCard[] = [];
  readonly pending = emptyCards();
  private readonly credentials = new Map<string, string>();
  private size: PageSize = "desktop";
  private fill = DEFAULT_VIEWPORT;
  private zoom = 1;
  private watchers = 0;
  private castPage: Page | null = null;
  private castListener: ((event: { data: string; sessionId: number; metadata: { deviceWidth: number; deviceHeight: number } }) => void) | null = null;
  private lastFrame = 0;
  /** The newest picture sent, so a view that opens later starts with it (a still page sends none). */
  latest: ScreencastFrame | null = null;
  private trailing: ReturnType<typeof setTimeout> | null = null;
  private unwatched: ReturnType<typeof setTimeout> | null = null;
  private closing = false;
  private suppressUp = false;
  private emitQueued = false;
  lastUsed = Date.now();
  pid: number | null = null;
  /** The pages a browser showed when it went to sleep, the front one first: "Open it again" brings them back. */
  private resume: string[] = [];

  constructor(private readonly deps: SessionDeps) {
    this.control = new BrowserControl(() => this.emit());
  }

  get key(): string { return this.deps.key; }
  /** The gate every address this browser opens passes. */
  get egress(): EgressGate { return this.deps.egress; }
  get watched(): boolean { return this.watchers > 0; }
  use(): void { this.lastUsed = Date.now(); }

  state(): PanelState {
    const tabs: TabView[] = [...this.tabs].filter(([page]) => !page.isClosed()).map(([page, tab]) => ({
      id: tab.id, title: tab.title || "New tab", url: page.url() === "about:blank" ? "" : page.url(), loading: tab.loading, active: page === this.active, byBot: tab.byBot,
    }));
    const viewport = this.active?.viewportSize() ?? this.viewportFor(this.size);
    return { key: this.key, status: this.status, control: this.control.view(), tabs, size: this.size, zoom: this.zoom, cards: [...this.cards], viewport, ...(this.problem ? { problem: this.problem } : {}) };
  }
  emit(): void {
    if (this.emitQueued) return;
    this.emitQueued = true;
    setTimeout(() => { this.emitQueued = false; this.deps.changed(this.state()); }, 30);
  }

  /** Starts the browser if it is not running. */
  async start(): Promise<BrowserContext> {
    if (this.context) return this.context;
    if (this.starting) return this.starting;
    this.status = "starting";
    this.problem = undefined;
    this.control.connecting = true;
    this.emit();
    this.starting = (async () => {
      const engine = await this.deps.engine();
      if (engine.state !== "ready") throw new Error(engine.state === "incomplete" ? `${engine.problem} Install the browser again in its panel.` : "The built-in browser isn't installed. Install it in the bot's Browser tab.");
      await mkdir(this.deps.folder, { recursive: true, mode: 0o700 });
      const context = await this.deps.launch(this.deps.folder, launchOptions(engine, this.deps.settings(), this.deps.language, this.deps.extensions()));
      await this.wire(context);
      return context;
    })();
    try {
      const context = await this.starting;
      this.context = context;
      this.status = "running";
      this.closing = false;
      this.pid = await readlink(join(this.deps.folder, "SingletonLock")).then((target) => Number(/-(\d+)$/.exec(basename(target))?.[1]) || null, () => null);
      this.deps.process(this.pid);
      const resume = this.resume.splice(0);
      if (resume.length) await this.reopen(resume);
      return context;
    } catch (error) {
      this.status = "crashed";
      this.problem = (error as Error).message;
      throw error;
    } finally {
      this.starting = null;
      this.control.connecting = false;
      this.use();
      this.emit();
    }
  }

  /** Opens the pages of a browser that slept: the front one in the first tab, the others behind it. */
  private async reopen(urls: string[]): Promise<void> {
    const front = this.active;
    if (!front) return;
    for (const url of urls.slice(1)) {
      const page = await this.context?.newPage().catch(() => null);
      if (page) void page.goto(url, { waitUntil: "commit", timeout: 20_000 }).catch(() => {});
    }
    this.select(front);
    void front.goto(urls[0]!, { waitUntil: "commit", timeout: 20_000 }).catch(() => {});
  }

  private async wire(context: BrowserContext): Promise<void> {
    await context.route("**/*", async (route) => {
      const request = route.request();
      const url = URL.parse(request.url());
      const reason = url ? await this.deps.egress.check(url) : null;
      if (reason && url) {
        if (request.isNavigationRequest()) this.card({ kind: "blocked", id: cardId(), host: url.hostname, reason: blockMessage(url.hostname, reason) });
        await route.abort("blockedbyclient").catch(() => {});
        return;
      }
      const auth = url ? this.credentials.get(url.origin) : undefined;
      await (auth ? route.continue({ headers: { ...request.headers(), authorization: auth } }) : route.continue()).catch(() => {});
    });
    await installPageScript(context, (card) => this.card(card));
    context.on("page", (page) => void this.adopt(page, this.opener));
    context.on("close", () => {
      if (this.context !== context) return;
      this.context = null;
      this.tabs.clear();
      this.active = null;
      this.castPage = null;
      this.deps.process(null);
      if (!this.closing) { this.status = "crashed"; this.problem = "The browser stopped unexpectedly. Reconnect to start it again."; }
      this.emit();
    });
    for (const page of context.pages()) await this.adopt(page, false);
    if (!this.active) await context.newPage();
  }
  /** Whether the next page a context opens was opened by a bot (set around the bot's own new-tab call). */
  private opener = false;

  private async adopt(page: Page, byBot: boolean): Promise<void> {
    if (this.tabs.has(page)) return;
    const tab: Tab = { id: `t${this.nextTab++}`, byBot, title: "", loading: false };
    this.tabs.set(page, tab);
    if (!this.active || byBot) this.select(page);
    this.health.watch(page);
    page.on("close", () => {
      this.tabs.delete(page);
      for (const [bot, entry] of this.botPages) if (entry === page) this.botPages.delete(bot);
      for (const [id, entry] of this.pending.dialogs) if (entry.page === page) { this.pending.dialogs.delete(id); this.dropCard(id); }
      if (this.active === page) this.select([...this.tabs.keys()].at(-1) ?? null);
      this.emit();
    });
    page.on("framenavigated", (frame) => {
      if (frame !== page.mainFrame()) return;
      tab.loading = true;
      const url = URL.parse(page.url());
      if (url && (url.protocol === "https:" || url.protocol === "http:")) this.deps.visited(siteOf(url.hostname));
      this.emit();
    });
    const titled = () => { tab.loading = false; void page.title().then((title) => { tab.title = title.slice(0, 200); this.emit(); }, () => {}); void this.applyZoom(page); };
    page.on("domcontentloaded", titled);
    page.on("load", titled);
    page.on("dialog", (dialog) => {
      const id = cardId();
      this.pending.dialogs.set(id, { page, dialog });
      this.card({ kind: "dialog", id, type: dialog.type() as "alert", message: dialog.message().slice(0, 2000), defaultValue: dialog.defaultValue().slice(0, 2000) });
    });
    page.on("filechooser", (chooser) => {
      const id = cardId();
      this.pending.files.set(id, { page, chooser });
      this.card({ kind: "file", id, multiple: chooser.isMultiple() });
    });
    page.on("download", (download) => void (async () => {
      const name = download.suggestedFilename().replace(/[/\\:\0]/g, "_").slice(0, 200) || "download";
      const folder = this.deps.downloads();
      await mkdir(folder, { recursive: true, mode: 0o700 });
      const path = await uniquePath(folder, name);
      await download.saveAs(path);
      this.card({ kind: "download", id: cardId(), name: basename(path), path });
    })().catch(() => {}));
    page.on("response", (response) => {
      if (response.status() !== 401 || response.request().resourceType() !== "document" || response.frame() !== page.mainFrame()) return;
      const realm = basicRealm(response.headers()["www-authenticate"]);
      if (realm === null) return;
      const origin = new URL(response.url()).origin;
      if ([...this.pending.auth.values()].some((entry) => entry.origin === origin)) return;
      const id = cardId();
      this.pending.auth.set(id, { page, origin, url: response.url() });
      this.card({ kind: "auth", id, origin, realm: realm.slice(0, 200) });
    });
    try {
      const cdp = await page.context().newCDPSession(page);
      tab.cdp = cdp;
      const agent = await cdp.send("Browser.getVersion").then((version) => version.userAgent, () => "");
      if (agent.includes("HeadlessChrome")) await cdp.send("Emulation.setUserAgentOverride", { userAgent: agent.replace("HeadlessChrome", "Chrome"), acceptLanguage: this.deps.language }).catch(() => {});
      await this.applySize(page);
      if (page === this.active && this.watchers > 0) await this.cast(page);
    } catch { /* The page closed while it was set up. */ }
    this.emit();
  }

  /** The DevTools session of a page, for lookups such as the image at a point. */
  cdpOf(page: Page): CDPSession | undefined { return this.tabs.get(page)?.cdp; }
  /** The front tab's address (empty for a new tab). */
  activeUrl(): string | null {
    const page = this.active;
    return page && !page.isClosed() && page.url() !== "about:blank" ? page.url() : null;
  }
  /** Shows a notice card over the live view, such as a saved image. */
  notice(card: Extract<BrowserCard, { kind: "download" }>): void { this.card(card); }

  private card(card: BrowserCard): void {
    this.cards = [...this.cards.filter((entry) => !(entry.kind === card.kind && (card.kind === "copied" || card.kind === "passkey"))), card].slice(-8);
    this.emit();
  }
  dropCard(id: string): void {
    this.cards = this.cards.filter((entry) => entry.id !== id);
    this.emit();
  }
  findCard(id: string): BrowserCard | undefined { return this.cards.find((entry) => entry.id === id); }
  /** The open dialog of a page, for the bot's browser_dialog tool. */
  dialogOf(page: Page): { id: string; type: string; message: string } | null {
    for (const [id, entry] of this.pending.dialogs) if (entry.page === page) return { id, type: entry.dialog.type(), message: entry.dialog.message() };
    return null;
  }
  async answerDialog(id: string, accept: boolean, text?: string): Promise<void> {
    const entry = this.pending.dialogs.get(id);
    if (!entry) throw new Error("This dialog is no longer open.");
    this.pending.dialogs.delete(id);
    this.dropCard(id);
    await (accept ? entry.dialog.accept(text) : entry.dialog.dismiss()).catch(() => {});
  }
  async answerFiles(id: string, paths: string[]): Promise<void> {
    const entry = this.pending.files.get(id);
    if (!entry) throw new Error("The page no longer asks for a file.");
    this.pending.files.delete(id);
    this.dropCard(id);
    if (paths.length) await entry.chooser.setFiles(paths);
  }
  async answerSelect(id: string, values: string[] | null): Promise<void> {
    const entry = this.pending.selects.get(id);
    this.pending.selects.delete(id);
    this.dropCard(id);
    if (!entry) return;
    if (values) await chooseOptions(entry.element, values);
    await entry.element.dispose().catch(() => {});
  }
  /** Signs in to a site's Basic auth with what the user typed, kept only in memory, and reloads. */
  async answerAuth(id: string, username: string | null, password: string | null): Promise<void> {
    const entry = this.pending.auth.get(id);
    this.pending.auth.delete(id);
    this.dropCard(id);
    if (!entry || username === null || password === null) return;
    this.credentials.set(entry.origin, `Basic ${Buffer.from(`${username}:${password}`).toString("base64")}`);
    // Chrome shows its own error page after a refused sign-in; open the address again.
    await entry.page.goto(entry.url, { timeout: 20_000 }).catch(() => {});
  }

  // Tabs ------------------------------------------------------------------

  select(page: Page | null): void {
    if (this.active === page) return;
    this.active = page;
    if (page) void page.bringToFront().catch(() => {});
    if (this.watchers > 0 && page) void this.cast(page);
    this.emit();
  }
  pageById(id: string): Page | undefined { return [...this.tabs].find(([, tab]) => tab.id === id)?.[0]; }
  tabOf(page: Page): Tab | undefined { return this.tabs.get(page); }
  pages(): Page[] { return [...this.tabs.keys()].filter((page) => !page.isClosed()); }
  /** The page a bot acts on: the tab it last used, else the front tab. */
  async pageFor(botId: string): Promise<Page> {
    const context = await this.start();
    let page = this.botPages.get(botId);
    if (!page || page.isClosed()) page = this.active && !this.active.isClosed() ? this.active : context.pages().at(-1);
    if (!page) page = await this.newPage(botId);
    this.botPages.set(botId, page);
    return page;
  }
  setBotPage(botId: string, page: Page): void { this.botPages.set(botId, page); this.select(page); }
  async newPage(botId: string | null): Promise<Page> {
    const context = await this.start();
    if (botId && [...this.tabs.values()].filter((tab) => tab.byBot).length >= MAX_BOT_TABS) throw new Error(`Bots have ${MAX_BOT_TABS} tabs open in this browser, the most they may. Close one with browser_tabs first.`);
    this.opener = botId !== null;
    try {
      const page = await context.newPage();
      await this.adopt(page, botId !== null);
      if (botId) this.botPages.set(botId, page);
      this.select(page);
      return page;
    } finally { this.opener = false; }
  }
  async closePage(page: Page): Promise<void> {
    if (this.pages().length <= 1) await this.newPage(null);
    await page.close({ runBeforeUnload: false }).catch(() => {});
  }

  // Page size and zoom ----------------------------------------------------

  private viewportFor(size: PageSize): { width: number; height: number } {
    if (size === "fill") return this.fill;
    const preset = PAGE_SIZES.find((entry) => entry.id === size)!;
    return { width: preset.width, height: preset.height };
  }
  async setSize(size: PageSize, fill?: { width: number; height: number }): Promise<void> {
    this.size = size;
    if (fill) this.fill = { width: clamp(Math.round(fill.width), 320, 2560), height: clamp(Math.round(fill.height), 240, 2560) };
    await Promise.all(this.pages().map((page) => this.applySize(page)));
    this.emit();
  }
  private async applySize(page: Page): Promise<void> {
    const viewport = this.viewportFor(this.size);
    await page.setViewportSize(viewport).catch(() => {});
    const preset = PAGE_SIZES.find((entry) => entry.id === this.size)!;
    const cdp = this.tabs.get(page)?.cdp;
    if (cdp) {
      await cdp.send("Emulation.setDeviceMetricsOverride", { ...viewport, deviceScaleFactor: preset.mobile ? 2 : 1, mobile: preset.mobile }).catch(() => {});
      await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: preset.mobile }).catch(() => {});
    }
  }
  async setZoom(zoom: number): Promise<void> {
    if (!ZOOM_LEVELS.includes(zoom as (typeof ZOOM_LEVELS)[number])) throw new Error("Choose a zoom level.");
    this.zoom = zoom;
    await Promise.all(this.pages().map((page) => this.applyZoom(page)));
    this.emit();
  }
  private async applyZoom(page: Page): Promise<void> {
    await page.evaluate((zoom) => { document.documentElement.style.zoom = zoom === 1 ? "" : String(zoom); }, this.zoom).catch(() => {});
  }

  // The live view ---------------------------------------------------------

  async watch(on: boolean, fill?: { width: number; height: number }): Promise<void> {
    this.watchers = Math.max(0, this.watchers + (on ? 1 : -1));
    this.use();
    if (on && this.unwatched) { clearTimeout(this.unwatched); this.unwatched = null; }
    if (fill && this.size === "fill") await this.setSize("fill", fill);
    if (this.watchers > 0 && this.active) await this.cast(this.active);
    if (this.watchers === 0) {
      await this.stopCast();
      // A hold ends a while after the user stops watching, so a forgotten hold never blocks the bots for long.
      if (this.control.userHolds) this.unwatched = setTimeout(() => this.control.handBack(), 2 * 60_000);
    }
  }
  private async cast(page: Page): Promise<void> {
    if (this.castPage === page) return;
    await this.stopCast();
    const cdp = this.tabs.get(page)?.cdp;
    if (!cdp) return;
    this.castPage = page;
    const listener = (event: { data: string; sessionId: number; metadata: { deviceWidth: number; deviceHeight: number } }) => {
      void cdp.send("Page.screencastFrameAck", { sessionId: event.sessionId }).catch(() => {});
      if (this.castPage !== page) return;
      const send = () => {
        this.lastFrame = Date.now();
        this.latest = { key: this.key, data: event.data, width: Math.round(event.metadata.deviceWidth), height: Math.round(event.metadata.deviceHeight), at: Date.now() };
        this.deps.frame(this.latest);
        this.retitle(page);
      };
      if (this.trailing) clearTimeout(this.trailing);
      const wait = FRAME_INTERVAL_MS - (Date.now() - this.lastFrame);
      if (wait <= 0) send(); else this.trailing = setTimeout(send, wait);
    };
    this.castListener = listener;
    cdp.on("Page.screencastFrame", listener);
    await cdp.send("Page.startScreencast", { format: "jpeg", quality: 72, maxWidth: 1920, maxHeight: 1920, everyNthFrame: 1 }).catch(() => {});
  }
  /** A page can change its title without navigating (typing, a chat count): the tab and the live picture follow. */
  private retitle(page: Page): void {
    const tab = this.tabs.get(page);
    if (!tab || tab.loading) return;
    void page.title().then((title) => {
      const next = title.slice(0, 200);
      if (next !== tab.title) { tab.title = next; this.emit(); }
    }, () => {});
  }
  private async stopCast(): Promise<void> {
    const page = this.castPage;
    this.castPage = null;
    const cdp = page ? this.tabs.get(page)?.cdp : undefined;
    if (cdp && this.castListener) cdp.off("Page.screencastFrame", this.castListener);
    this.castListener = null;
    if (cdp) await cdp.send("Page.stopScreencast").catch(() => {});
  }
  /** Hosts the egress gate blocked since the last call. */
  blocked() { return this.deps.egress.drain(); }
  /** Draws the bot's pointer where it acts. */
  pointAt(x: number, y: number): void { this.deps.cursor({ key: this.key, x, y, at: Date.now() }); }

  /** Relays one input event from the user to the front page. */
  async input(event: BrowserInput): Promise<void> {
    const page = this.active;
    if (!page || page.isClosed()) throw new Error("No page is open.");
    this.use();
    this.control.touch();
    switch (event.type) {
      case "move": await page.mouse.move(event.x, event.y); return;
      case "down": {
        if ((event.button ?? "left") === "left") {
          const select = await selectAt(page, event.x, event.y).catch(() => null);
          if (select) {
            this.pending.selects.set(select.card.id, { page, element: select.element });
            this.card(select.card);
            this.suppressUp = true;
            return;
          }
        }
        await page.mouse.move(event.x, event.y);
        await page.mouse.down({ button: event.button ?? "left", clickCount: event.clicks ?? 1 });
        return;
      }
      case "up":
        if (this.suppressUp) { this.suppressUp = false; return; }
        await page.mouse.move(event.x, event.y);
        await page.mouse.up({ button: event.button ?? "left", clickCount: event.clicks ?? 1 });
        return;
      case "wheel": await page.mouse.move(event.x, event.y); await page.mouse.wheel(clamp(event.dx, -5000, 5000), clamp(event.dy, -5000, 5000)); return;
      case "keydown": await page.keyboard.down(event.key); return;
      case "keyup": await page.keyboard.up(event.key); return;
      case "text": await page.keyboard.insertText(event.text); return;
    }
  }

  /** Closes the browser (its tabs); the profile and its sign-ins stay. */
  async close(status: "stopped" | "asleep" = "stopped"): Promise<void> {
    this.closing = true;
    // Only a browser closed for being unused reopens its pages; a stop or restart starts blank.
    const open = this.pages().filter((page) => /^https?:/i.test(page.url())).map((page) => page.url());
    const active = this.active && /^https?:/i.test(this.active.url()) ? this.active.url() : null;
    this.resume = status === "asleep" ? [...active ? [active] : [], ...open.filter((url) => url !== active)].slice(0, 10) : [];
    await this.stopCast();
    const context = this.context ?? (this.starting ? await this.starting.catch(() => null) : null);
    this.context = null;
    this.tabs.clear();
    this.botPages.clear();
    this.active = null;
    for (const map of Object.values(this.pending)) map.clear();
    this.cards = [];
    this.control.handBack();
    await context?.close().catch(() => {});
    this.deps.process(null);
    this.status = status;
    this.problem = undefined;
    this.emit();
  }
  dispose(): void { this.control.dispose(); if (this.trailing) clearTimeout(this.trailing); if (this.unwatched) clearTimeout(this.unwatched); }
}

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, Number.isFinite(value) ? value : 0));

export async function uniquePath(folder: string, name: string): Promise<string> {
  const { access } = await import("node:fs/promises");
  const dot = name.lastIndexOf(".");
  const stem = dot > 0 ? name.slice(0, dot) : name;
  const ext = dot > 0 ? name.slice(dot) : "";
  for (let index = 0; index < 1000; index++) {
    const path = join(folder, index ? `${stem} (${index})${ext}` : name);
    if (!await access(path).then(() => true, () => false)) return path;
  }
  return join(folder, `${stem}-${Date.now()}${ext}`);
}
