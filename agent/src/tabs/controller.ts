/**
 * Tabs in the terminal UI: several sessions open at once, each its own conversation, folder and
 * model, one of them in front.
 *
 * The agent's terminal UI draws one session (the session runtime's current one). A tab switch
 * parks the current session without ending it and puts another in the runtime: the parked
 * session keeps running (its model calls and tools go on), it just no longer draws. Its extensions
 * see the screen through a per-tab proxy (ui-proxy.ts) that keeps what they set up for when the
 * tab comes back and holds its questions until then. The tab bar above the prompt shows every
 * tab with what it is doing: `*` working, `?` waiting for your answer, `+` new output, `!`
 * interrupted.
 *
 * Tabs are saved per folder (store.ts) and reopen with their transcripts the next time exp-code
 * starts there: the tab that was in front is opened at once, the others when you first switch to
 * them. A run that was going when exp-code quit or crashed is marked interrupted and never re-run.
 *
 * The crons tab (kind `cron`) shows the scheduled runs this window starts (cron/extension.ts);
 * it takes no input.
 */

import { randomBytes } from "node:crypto";
import { basename, resolve } from "node:path";
import type { AgentSession, AgentSessionEvent, AgentSessionServices, ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import type { Component } from "@earendil-works/pi-tui";
import { matchesKey } from "@earendil-works/pi-tui";
import { setHotkeys } from "../cli/hotkeys.js";
import { describeHolder, OPEN_TAB_SESSIONS, type SessionLocks } from "../cli/session-lock.js";
import { describeActivity, firstUserText, MAX_TABS, renderTabBar, stepIndex, TAB_HOTKEY_ROWS, TAB_KEYS, type TabActivity, tabTitle, type TabView } from "./model.js";
import type { StoredTab, TabStore } from "./store.js";
import { TabUi } from "./ui-proxy.js";

/** A session with what the runtime keeps beside it. */
export interface TabParts {
  session: AgentSession;
  services: AgentSessionServices;
  diagnostics: unknown[];
  modelFallbackMessage: string | undefined;
}

/** The parts of the agent's terminal UI (InteractiveMode) and session runtime the tabs use. */
export interface TabHost {
  runtimeHost: {
    session: AgentSession;
    services: AgentSessionServices;
    diagnostics: unknown[];
    modelFallbackMessage: string | undefined;
    apply(parts: TabParts): void;
    createRuntime(options: { cwd: string; agentDir: string; sessionManager: SessionManager; sessionStartEvent?: unknown; projectTrustContext?: unknown }): Promise<TabParts>;
    rebindSession?: (session: AgentSession) => Promise<void>;
    setRebindSession(rebind: (session: AgentSession) => Promise<void>): void;
  };
  session: AgentSession;
  ui: { addInputListener(handler: (data: string) => { consume?: boolean } | undefined): () => void; requestRender(): void; focusedComponent?: unknown };
  editor: { getText(): string; setText(text: string): void; getExpandedText?(): string };
  defaultEditor: { onSubmit?: (text: string) => unknown };
  unsubscribe?: () => void;
  widgetContainerAbove: { children: unknown[] };
  extensionDialogs: unknown[];
  isShuttingDown?: boolean;
  expTabSwitched?: () => void;
  resetExtensionUI(): void;
  rebindCurrentSession(options?: { renderBeforeBind?: boolean }): Promise<void>;
  renderCurrentSessionState(): void;
  subscribeToAgent(): void;
  applyRuntimeSettings(): void;
  setupAutocompleteProvider(): void;
  setupExtensionShortcuts(runner: unknown): void;
  updateEditorBorderColor(): void;
  updateTerminalTitle(): void;
  handleEvent(event: unknown): Promise<void>;
  renderWidgets(): void;
  programStatus: { reset(): void };
  footer: { invalidate(): void };
  themeController: { applyFromSettings(): void };
  createProjectTrustContext(cwd: string): unknown;
  showStatus(message: string): void;
  showWarning(message: string): void;
  showError(message: string): void;
  clearStatusIndicator(): void;
}

/** One tab. */
export class Tab {
  parts: TabParts | undefined;
  /** Its session's extensions are bound (to its UI proxy, or headless for a cron run). */
  bound = false;
  ui: TabUi | undefined;
  activity: "idle" | "working" = "idle";
  unread = false;
  interrupted: boolean;
  running = false;
  draft: string | undefined;
  stopWatching: (() => void) | undefined;

  constructor(
    readonly id: string,
    readonly kind: "chat" | "cron",
    public cwd: string,
    public sessionFile: string | undefined,
    public title: string,
    interrupted = false
  ) {
    this.interrupted = interrupted;
  }

  get state(): TabActivity {
    if ((this.ui?.pendingCount ?? 0) > 0) return "approval";
    return this.activity;
  }
}

export interface TabControllerOptions {
  launchCwd: string;
  /** exp-code's agent directory. */
  agentDir: string;
  /** Where tabs are saved; undefined saves nothing (another exp-code owns this folder's tabs, or no sessions are saved). */
  store?: TabStore;
  /** Tabs to reopen, the one in front first or named by `activeId`. */
  restore?: { tabs: StoredTab[]; activeId?: string };
  locks?: SessionLocks;
  /** A line to show once the UI is up (why tabs are not saved, for instance). */
  notice?: string;
}

const newId = () => randomBytes(4).toString("hex");

/** The tabs of the one terminal UI in this process. */
export class TabController {
  readonly tabs: Tab[] = [];
  private host: TabHost | undefined;
  private active: Tab | undefined;
  private binding: AgentSession | undefined;
  private switching: Promise<unknown> = Promise.resolve();
  private theme: ExtensionUIContext["theme"] | undefined;
  private readonly bar: Component;

  constructor(readonly options: TabControllerOptions) {
    this.bar = { render: (width: number) => this.renderBar(width), invalidate: () => {} };
    (process as unknown as Record<symbol, () => string[]>)[OPEN_TAB_SESSIONS] = () => this.tabs.map((tab) => tab.sessionFile).filter((file): file is string => file !== undefined);
  }

  get activeTab(): Tab | undefined {
    return this.active;
  }

  /** The terminal UI is starting (InteractiveMode.init): follow its session runtime. */
  attachHost(host: TabHost): void {
    this.host = host;
    const runtime = host.runtimeHost;
    const rebind = runtime.rebindSession;
    // `/new`, `/resume`, `/fork` and `/import` replace the front tab's session.
    runtime.setRebindSession(async (session) => {
      this.adoptReplacement(session);
      await rebind?.(session);
    });
  }

  /** The UI finished starting: the tabs, the bar, the keys. */
  afterInit(): void {
    const host = this.requireHost();
    const session = host.runtimeHost.session;
    const file = session.sessionFile;
    const restore = this.options.restore?.tabs ?? [];
    const match = restore.find((tab) => file !== undefined && resolve(tab.sessionFile) === resolve(file));
    const front = new Tab(match?.id ?? newId(), "chat", session.sessionManager.getCwd(), file, match?.title ?? "new", match?.interrupted ?? false);
    front.parts = this.currentParts();
    front.bound = true;
    front.ui = this.uiOf(session);
    this.tabs.push(front);
    this.active = front;
    this.watch(front);
    for (const stored of restore) {
      if (stored === match || this.tabs.length >= MAX_TABS) continue;
      this.tabs.push(new Tab(stored.id, "chat", stored.cwd, stored.sessionFile, stored.title, stored.interrupted));
    }
    // Keep the saved order: the front tab goes back to its place.
    if (match !== undefined) {
      const order = restore.map((tab) => tab.id);
      this.tabs.sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id));
    }
    this.refreshTitle(front);
    setHotkeys("tabs", TAB_HOTKEY_ROWS);
    host.ui.addInputListener((data) => this.onKey(data));
    host.renderWidgets();
    this.save();
    if (this.options.notice !== undefined) host.showStatus(this.options.notice);
    const reopened = this.tabs.length - 1;
    if (reopened > 0) host.showStatus(`Reopened ${reopened + 1} tabs from your last exp-code here (Alt+. / Alt+, switch, /tabs lists them).`);
    if (front.interrupted) host.showWarning(interruptedNotice());
  }

  private requireHost(): TabHost {
    if (this.host === undefined) throw new Error("The terminal UI is not running.");
    return this.host;
  }

  private currentParts(): TabParts {
    const runtime = this.requireHost().runtimeHost;
    return { session: runtime.session, services: runtime.services, diagnostics: runtime.diagnostics, modelFallbackMessage: runtime.modelFallbackMessage };
  }

  private readonly uis = new WeakMap<AgentSession, TabUi>();

  private uiOf(session: AgentSession): TabUi | undefined {
    return this.uis.get(session);
  }

  /** Called around InteractiveMode.bindCurrentSessionExtensions: the session being bound. */
  setBinding(session: AgentSession | undefined): void {
    this.binding = session;
  }

  /** InteractiveMode.createExtensionUIContext: the session being bound gets its tab's proxy. */
  wrapUi(real: ExtensionUIContext, session: AgentSession): ExtensionUIContext {
    this.theme ??= real.theme;
    if (this.binding !== session) return real;
    const ui = new TabUi(real, {
      isActive: () => this.host?.runtimeHost.session === session,
      onPendingChanged: () => this.onPendingChanged(session),
      onBackgroundNote: () => this.markUnread(session)
    });
    this.uis.set(session, ui);
    const tab = this.tabs.find((candidate) => candidate.parts?.session === session);
    if (tab !== undefined) tab.ui = ui;
    return ui.context;
  }

  private tabOf(session: AgentSession): Tab | undefined {
    return this.tabs.find((tab) => tab.parts?.session === session);
  }

  private onPendingChanged(session: AgentSession): void {
    const tab = this.tabOf(session);
    if (tab === undefined) return;
    if (tab !== this.active && tab.state === "approval") {
      const index = this.tabs.indexOf(tab) + 1;
      this.host?.showStatus(`Tab ${index} (${tab.title}) is waiting for your answer: Alt+${index} switches to it.`);
    }
    this.redraw();
  }

  private markUnread(session: AgentSession): void {
    const tab = this.tabOf(session);
    if (tab !== undefined && tab !== this.active) tab.unread = true;
    this.redraw();
  }

  /** The front tab's session was replaced (`/new`, `/resume`, `/fork`). */
  private adoptReplacement(session: AgentSession): void {
    const tab = this.active;
    if (tab === undefined || this.host === undefined) return;
    tab.stopWatching?.();
    tab.parts = this.currentParts();
    tab.bound = true;
    tab.sessionFile = session.sessionFile;
    tab.cwd = session.sessionManager.getCwd();
    tab.interrupted = false;
    tab.title = "new";
    this.watch(tab);
    this.refreshTitle(tab);
    this.save();
    // The proxy is made while the replacement binds; pick it up once that is done.
    queueMicrotask(() => {
      tab.ui = this.uiOf(session) ?? tab.ui;
    });
  }

  /** Follow a tab's session: working, finished, new output. */
  private watch(tab: Tab): void {
    tab.stopWatching?.();
    const session = tab.parts?.session;
    if (session === undefined) return;
    tab.stopWatching = session.subscribe((event: AgentSessionEvent) => {
      switch (event.type) {
        case "agent_start":
          tab.activity = "working";
          tab.interrupted = false;
          if (!tab.running) {
            tab.running = true;
            this.save();
          }
          break;
        case "agent_settled":
          tab.activity = "idle";
          if (tab !== this.active) tab.unread = true;
          tab.running = false;
          this.refreshTitle(tab);
          this.save();
          break;
        case "message_end":
          if (tab !== this.active && event.message.role === "assistant") tab.unread = true;
          if (event.message.role === "user") this.refreshTitle(tab);
          break;
        case "session_info_changed":
          this.refreshTitle(tab);
          this.save();
          break;
        default:
          return;
      }
      this.redraw();
    });
  }

  private refreshTitle(tab: Tab): void {
    const session = tab.parts?.session;
    if (session === undefined) return;
    const name = session.sessionManager.getSessionName();
    const first = firstUserText(session.messages);
    tab.title = tabTitle({ ...(name === undefined ? {} : { sessionName: name }), ...(first === undefined ? {} : { firstMessage: first }), stored: tab.title, cwd: tab.cwd, launchCwd: this.options.launchCwd, kind: tab.kind });
    if (tab.sessionFile === undefined && session.sessionFile !== undefined) tab.sessionFile = session.sessionFile;
  }

  /** What the bar shows. */
  views(): TabView[] {
    return this.tabs.map((tab) => ({ title: tab.title, activity: tab.state, unread: tab.unread, interrupted: tab.interrupted, kind: tab.kind, active: tab === this.active }));
  }

  private renderBar(width: number): string[] {
    if (this.tabs.length < 2) return [];
    const theme = this.theme;
    const style = theme === undefined
      ? undefined
      : {
          active: (text: string) => theme.inverse(theme.bold(text)),
          inactive: (text: string) => theme.fg("muted", text),
          attention: (text: string) => theme.fg("warning", text),
          dim: (text: string) => theme.fg("dim", text)
        };
    return [renderTabBar(this.views(), width, style)];
  }

  /** InteractiveMode.renderWidgets ran: put the bar on top of the widgets above the prompt. */
  mountBar(): void {
    const container = this.host?.widgetContainerAbove;
    if (container === undefined || this.tabs.length < 2) return;
    if (!container.children.includes(this.bar)) container.children.unshift(this.bar);
  }

  private redraw(): void {
    const host = this.host;
    if (host === undefined) return;
    const container = host.widgetContainerAbove;
    const shown = container.children.includes(this.bar);
    if (shown !== this.tabs.length >= 2) host.renderWidgets();
    host.ui.requestRender();
  }

  private save(): void {
    const store = this.options.store;
    if (store === undefined) return;
    try {
      store.save(this.stored(), this.active?.kind === "chat" ? this.active.id : this.tabs.find((tab) => tab.kind === "chat")?.id);
    } catch {
      // A failed save keeps the previous file; the next change tries again.
    }
  }

  private stored(): StoredTab[] {
    return this.tabs
      .filter((tab) => tab.kind === "chat" && tab.sessionFile !== undefined)
      .map((tab) => ({ id: tab.id, sessionFile: tab.sessionFile!, cwd: tab.cwd, title: tab.title, running: tab.running || tab.activity === "working", interrupted: tab.interrupted }));
  }

  /** Tab keys reach the tabs only while the prompt has focus (a dialog or picker keeps its keys). */
  private onKey(data: string): { consume: true } | undefined {
    const host = this.host;
    if (host === undefined || host.ui.focusedComponent !== host.editor || host.extensionDialogs.length > 0) return undefined;
    const run = (action: () => Promise<unknown>) => {
      void action().catch((error: unknown) => host.showError(`Tabs: ${(error as Error).message}`));
      return { consume: true as const };
    };
    if (matchesKey(data, TAB_KEYS.new)) return run(() => this.newTab());
    if (matchesKey(data, TAB_KEYS.close)) return run(() => this.closeTab());
    if (matchesKey(data, TAB_KEYS.next)) return run(() => this.step(1));
    if (matchesKey(data, TAB_KEYS.previous)) return run(() => this.step(-1));
    const jump = TAB_KEYS.jump.findIndex((key) => matchesKey(data, key));
    if (jump >= 0) return run(() => this.jump(jump));
    return undefined;
  }

  /** Go `step` tabs to the right (negative: left). */
  step(step: number): Promise<void> {
    if (this.tabs.length < 2 || this.active === undefined) return Promise.resolve();
    return this.activate(this.tabs[stepIndex(this.tabs.indexOf(this.active), this.tabs.length, step)]!);
  }

  /** Go to tab `index` (0-based). */
  jump(index: number): Promise<void> {
    const tab = this.tabs[index];
    if (tab === undefined) {
      this.host?.showStatus(`There is no tab ${index + 1}.`);
      return Promise.resolve();
    }
    return this.activate(tab);
  }

  /** Run tab changes one at a time. */
  private serial<T>(work: () => Promise<T>): Promise<T> {
    const next = this.switching.then(work, work);
    this.switching = next.catch(() => undefined);
    return next;
  }

  /** Open a new tab with a new session, in `cwd` (default: the front tab's folder). */
  newTab(cwd?: string): Promise<void> {
    return this.serial(async () => {
      const host = this.requireHost();
      if (this.tabs.length >= MAX_TABS) {
        host.showWarning(`At most ${MAX_TABS} tabs are open at once. Close one first (Alt+W or /tabs close).`);
        return;
      }
      const folder = resolve(this.active?.cwd ?? this.options.launchCwd, cwd ?? ".");
      const current = host.runtimeHost.session.sessionManager;
      const sessionManager = current.isPersisted() ? SessionManager.create(folder, folder === current.getCwd() ? current.getSessionDir() : undefined) : SessionManager.inMemory(folder);
      const parts = await host.runtimeHost.createRuntime({
        cwd: folder,
        agentDir: this.options.agentDir,
        sessionManager,
        sessionStartEvent: { type: "session_start", reason: "new" },
        projectTrustContext: host.createProjectTrustContext(folder)
      });
      const tab = new Tab(newId(), "chat", folder, parts.session.sessionFile, "new");
      tab.parts = parts;
      this.tabs.splice(this.active === undefined ? this.tabs.length : this.tabs.indexOf(this.active) + 1, 0, tab);
      this.watch(tab);
      await this.show(tab);
    });
  }

  /** Bring a tab to the front. */
  activate(target: Tab): Promise<void> {
    return this.serial(() => this.show(target));
  }

  /** Load a reopened tab's session the first time it comes to the front. */
  private async load(tab: Tab): Promise<TabParts> {
    const host = this.requireHost();
    if (tab.sessionFile === undefined) throw new Error("This tab has no saved session.");
    const holder = this.options.locks?.holder(tab.sessionFile);
    if (holder !== undefined) throw new Error(`${describeHolder(holder)} Close it there first.`);
    const sessionManager = SessionManager.open(tab.sessionFile, undefined);
    const cwd = sessionManager.getCwd();
    const parts = await host.runtimeHost.createRuntime({
      cwd,
      agentDir: this.options.agentDir,
      sessionManager,
      sessionStartEvent: { type: "session_start", reason: "resume" },
      projectTrustContext: host.createProjectTrustContext(cwd)
    });
    tab.cwd = cwd;
    return parts;
  }

  private async show(target: Tab): Promise<void> {
    const host = this.requireHost();
    const outgoing = this.active;
    if (target === outgoing) return;
    if (target.parts === undefined) target.parts = await this.load(target);
    this.watch(target);
    if (outgoing !== undefined) {
      outgoing.parts = this.currentParts();
      outgoing.draft = host.editor.getExpandedText?.() ?? host.editor.getText();
      if (outgoing.ui !== undefined) outgoing.ui.draft = outgoing.draft;
    }
    host.unsubscribe?.();
    host.unsubscribe = undefined;
    outgoing?.ui?.detach();
    host.clearStatusIndicator();
    host.resetExtensionUI();
    host.runtimeHost.apply(target.parts);
    this.active = target;
    target.unread = false;
    host.expTabSwitched?.();
    if (!target.bound) {
      this.setBinding(target.parts.session);
      try {
        await host.rebindCurrentSession({ renderBeforeBind: true });
      } finally {
        this.setBinding(undefined);
      }
      host.themeController.applyFromSettings();
      target.bound = true;
      target.ui = this.uiOf(target.parts.session);
    } else {
      this.reattach(target);
    }
    const draft = target.ui?.draft ?? target.draft;
    host.editor.setText(draft ?? "");
    target.ui?.attach();
    this.refreshTitle(target);
    host.renderWidgets();
    this.save();
    if (target.interrupted) host.showWarning(interruptedNotice());
    host.ui.requestRender();
  }

  /** Draw a parked tab's session again, as if the UI had never left it. */
  private reattach(tab: Tab): void {
    const host = this.requireHost();
    const session = tab.parts!.session;
    host.programStatus.reset();
    host.applyRuntimeSettings();
    host.renderCurrentSessionState();
    host.subscribeToAgent();
    host.setupAutocompleteProvider();
    host.setupExtensionShortcuts((session as unknown as { extensionRunner: unknown }).extensionRunner);
    if (session.isStreaming) {
      // The run goes on: show the working line and the reply streaming so far.
      void host.handleEvent({ type: "turn_start" });
      const partial = (session as unknown as { agent?: { state?: { streamingMessage?: { role?: string } } } }).agent?.state?.streamingMessage;
      if (partial?.role === "assistant") void host.handleEvent({ type: "message_start", message: partial });
    }
    host.footer.invalidate();
    host.updateEditorBorderColor();
    host.updateTerminalTitle();
  }

  /** Close a tab (default: the front one). Its running work is stopped. */
  closeTab(tab: Tab | undefined = this.active): Promise<void> {
    return this.serial(async () => {
      const host = this.requireHost();
      if (tab === undefined) return;
      if (this.tabs.length === 1) {
        host.showStatus("This is the last tab. /quit (or Ctrl+D) quits exp-code.");
        return;
      }
      if (tab.activity === "working" && this.active?.ui !== undefined) {
        const ok = await this.active.ui.real.confirm("Close this tab?", `${tab.title} is still working; closing it stops the run.`);
        if (!ok) return;
      }
      if (tab === this.active) {
        const index = this.tabs.indexOf(tab);
        await this.show(this.tabs[index + 1] ?? this.tabs[index - 1]!);
      }
      this.tabs.splice(this.tabs.indexOf(tab), 1);
      await this.dispose(tab);
      host.renderWidgets();
      this.save();
      host.showStatus(`Closed tab ${tab.title}.`);
    });
  }

  /** End a parked tab's session. */
  private async dispose(tab: Tab): Promise<void> {
    tab.stopWatching?.();
    tab.ui?.dispose();
    const session = tab.parts?.session;
    tab.parts = undefined;
    if (session === undefined) return;
    try {
      await session.abort();
      const runner = (session as unknown as { extensionRunner?: { hasHandlers(type: string): boolean; emit(event: unknown): Promise<unknown> } }).extensionRunner;
      if (runner?.hasHandlers("session_shutdown")) await runner.emit({ type: "session_shutdown", reason: "quit" });
    } catch {
      // A session that cannot shut down cleanly is still disposed.
    }
    session.dispose();
    if (tab.sessionFile !== undefined) this.options.locks?.release(tab.sessionFile);
  }

  /**
   * exp-code is quitting: background runs stop (their tabs are marked interrupted so the next start
   * says so instead of running them again), the tabs are saved, the background sessions ended.
   * On a signal (the terminal closed) nothing is written: the saved tabs already say which runs
   * were going (`running`), so the next start marks them interrupted all the same.
   */
  async beforeShutdown(fromSignal = false): Promise<void> {
    const host = this.host;
    if (host === undefined) return;
    for (const tab of this.tabs) {
      const session = tab === this.active ? host.runtimeHost.session : tab.parts?.session;
      if (tab.kind === "chat" && session?.isStreaming === true) tab.interrupted = true;
      tab.running = false;
      tab.activity = "idle";
    }
    const store = fromSignal ? undefined : this.options.store;
    try {
      store?.release(this.stored(), this.active?.kind === "chat" ? this.active.id : this.tabs.find((tab) => tab.kind === "chat")?.id);
    } catch {
      // Saving tabs never blocks quitting.
    }
    const parked = this.tabs.filter((tab) => tab !== this.active && tab.parts !== undefined);
    await Promise.race([Promise.all(parked.map((tab) => this.dispose(tab))), new Promise((done) => setTimeout(done, 3000).unref())]);
  }

  /** A prompt that failed in a background tab (the main loop no longer waits for it). */
  backgroundError(session: AgentSession, message: string): void {
    const tab = this.tabOf(session);
    if (tab === undefined) return;
    tab.unread = true;
    tab.ui?.context.notify(message, "error");
    this.redraw();
  }

  /** Whether the front tab takes no input (the crons tab). */
  frontIsReadOnly(): boolean {
    return this.active?.kind === "cron";
  }

  /** Whether a tab shows this session (the crons tab keeps its latest run's). */
  holds(session: AgentSession): boolean {
    return this.tabs.some((tab) => tab.parts?.session === session);
  }

  /** Bring the crons tab to the front; false when there is none yet. */
  async showCronTab(): Promise<boolean> {
    const tab = this.tabs.find((candidate) => candidate.kind === "cron");
    if (tab === undefined) return false;
    await this.activate(tab);
    return true;
  }

  /** The tab of a session file, if one is open. */
  tabForFile(sessionFile: string): Tab | undefined {
    return this.tabs.find((tab) => tab.sessionFile !== undefined && resolve(tab.sessionFile) === resolve(sessionFile));
  }

  /** Open a saved session in a new tab (or bring its tab to the front). */
  openSession(sessionFile: string): Promise<void> {
    const open = this.tabForFile(sessionFile);
    if (open !== undefined) return this.activate(open);
    if (this.tabs.length >= MAX_TABS) {
      this.host?.showWarning(`At most ${MAX_TABS} tabs are open at once. Close one first (Alt+W or /tabs close).`);
      return Promise.resolve();
    }
    const tab = new Tab(newId(), "chat", this.options.launchCwd, sessionFile, basename(sessionFile));
    this.tabs.splice(this.active === undefined ? this.tabs.length : this.tabs.indexOf(this.active) + 1, 0, tab);
    return this.activate(tab).catch((error: unknown) => {
      this.tabs.splice(this.tabs.indexOf(tab), 1);
      throw error;
    });
  }

  /**
   * Show a cron run in the crons tab (made when first needed). Its session was built and bound by
   * the cron runner; the tab takes no input. The previous run's session is ended.
   */
  showCronSession(parts: Pick<TabParts, "session" | "services">, title: string): Promise<void> {
    return this.serial(async () => {
      const host = this.requireHost();
      let tab = this.tabs.find((candidate) => candidate.kind === "cron");
      if (tab === undefined) {
        if (this.tabs.length >= MAX_TABS) return;
        tab = new Tab(newId(), "cron", parts.services.cwd, undefined, "crons");
        this.tabs.push(tab);
      }
      const previous = tab.parts;
      const full: TabParts = { ...parts, diagnostics: [], modelFallbackMessage: undefined };
      if (tab === this.active) {
        host.unsubscribe?.();
        host.unsubscribe = undefined;
        host.resetExtensionUI();
        host.runtimeHost.apply(full);
      }
      tab.parts = full;
      tab.bound = true;
      tab.cwd = parts.services.cwd;
      tab.sessionFile = parts.session.sessionFile;
      tab.title = title;
      this.watch(tab);
      if (tab === this.active) this.reattach(tab);
      if (previous !== undefined && previous.session !== parts.session && !previous.session.isStreaming) previous.session.dispose();
      host.renderWidgets();
    });
  }

  /** `/tabs`: every tab with its folder, model and state. */
  describe(): string {
    return this.tabs
      .map((tab, index) => {
        const session = tab === this.active ? this.host?.runtimeHost.session : tab.parts?.session;
        const model = session?.model === undefined ? "" : ` · ${session.model.id}`;
        const front = tab === this.active ? " (in front)" : "";
        const state = describeActivity({ activity: tab.state, unread: tab.unread, interrupted: tab.interrupted });
        return `${index + 1}. ${tab.kind === "cron" ? "crons" : tab.title}${front} · ${state} · ${tab.cwd}${model}${tab.parts === undefined ? " · not loaded yet" : ""}`;
      })
      .join("\n");
  }
}

function interruptedNotice(): string {
  return "This tab's last run was interrupted when exp-code closed. It was not run again: send a message to continue.";
}
