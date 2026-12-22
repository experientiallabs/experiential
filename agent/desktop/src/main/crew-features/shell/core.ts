import { randomUUID } from "node:crypto";
import { recordDecision } from "../../crew/decisions.js";
import { join } from "node:path";
import type { RunEndStatus, RunEvent } from "../../../../../src/runner/protocol.js";
import { CREW_STOP_ALL_GRACE_MS, crewAgentName, type CrewBot, type CrewChannel, type CrewChat, type DesktopEvent, type SkillRef } from "../../../shared.js";
import { approvalPhrase } from "../../../renderer/crew/tool-phrase.js";
import { bannerText, cardAsk } from "./banner-text.js";
import { resolveLocale, translate, type LocaleCode, type MessageKey, type Vars } from "../../../renderer/crew/locales/index.js";
import type { CrewFeatureContext, CrewRunPlan } from "../types.js";
import { linkFor, parseCrewLink, resolveCrewLink } from "./deep-links.js";
import { diagnosticsBundle, ShellLog } from "./diagnostics.js";
import { periodStart, SpendLedger, type BotSpend, type CapStatus, type RunRecord } from "./ledger.js";
import { CrewNotifier, type CrewNotice, type FeedEntry } from "./notifications.js";
import type { NotificationTest, ShellPlatform } from "./platform.js";
import { KeepAwake } from "./power.js";
import { applyChange, checkedCap, extensionOf, normalizedSettings, notifyRules, type NotifyRule, type ShellExtension, type ShellSettings, type SpendCap } from "./settings.js";
import { trayMenu, trayTooltip, type TrayAction } from "./tray.js";
import { SecretVault } from "./vault.js";
import { LoginVault } from "./logins.js";

/** Why a message waits instead of running. */
export type HoldReason = "all-paused" | "paused" | "cap" | "app-cap" | "channel-cap";
/** Why a chat would hold a new message now, and the cap behind it (see `CrewShell.holdFor`). */
export interface ChatHold { reason: HoldReason; cap?: { credits: number; period: SpendCap["period"]; resetsAt: number | null } }
/** A message to a paused or capped bot, waiting in the run scheduler's queue until the bot may work again (`id` is the queue item's). */
export interface HeldMessage { id: string; chat: CrewChat; botId: string; prompt: string; at: number; reason: HoldReason; skill?: SkillRef }
export interface BotStatus { paused: boolean; hold: HoldReason | null; cap: CapStatus | null; notify: NotifyRule; spend: BotSpend }
/** Everything the renderer shows of the shell, in one read. */
export interface ShellStatus {
  settings: ShellSettings;
  locale: LocaleCode;
  systemLocale: string;
  bots: Record<string, BotStatus>;
  channels: Record<string, { notify: NotifyRule; cap: CapStatus | null; hold: HoldReason | null }>;
  appCap: CapStatus | null;
  appSpend: { today: number; month: number; total: number };
  held: HeldMessage[];
  feedUnread: number;
  /** What the last test banner showed: the system shows Crew's banners, refused them, or nobody tested yet. */
  notificationState: "on" | "blocked" | "unknown";
  /** The system's words when the last test was refused. */
  notificationProblem: string | null;
  keepingAwake: boolean;
  onBattery: boolean;
  loginSupported: boolean;
  onboarding: { needed: boolean; suggestedName: string };
}

const keyOf = (chat: CrewChat) => `${chat.kind}:${chat.id}`;
const same = (a: CrewChat | null, b: CrewChat) => !!a && a.kind === b.kind && a.id === b.id;
const LINK_WAIT_MS = 120_000;
const RECHECK_MS = 60_000;

/** Crew's app shell: notifications, badge, tray, keep-awake, pausing, spend caps, links, secrets and diagnostics. */
export class CrewShell {
  settings: ShellSettings = normalizedSettings(null);
  readonly ledger = new SpendLedger();
  readonly log: ShellLog;
  readonly notifier: CrewNotifier;
  readonly vault: SecretVault;
  /** Website logins the browser fill tool types (S-067); sealed like the vault. */
  readonly logins: LoginVault;
  private readonly keepAwake: KeepAwake;
  /** Caps already announced, by `bot:<id>:<window start>` or `app:<window start>`: one notice per cap and window. */
  private announced = new Set<string>();
  /** Who answers each conversation's current run. */
  private readonly speakers = new Map<string, string>();
  private readonly runText = new Map<string, string>();
  private readonly asked = new Set<string>();
  /** Runs whose ending another feature announces (`claimRunNotice`). */
  private readonly claimedNotices = new Set<string>();
  private readonly seenApprovals = new Set<string>();
  private visibleChat: CrewChat | null = null;
  private rendererReady = false;
  private pendingLinks: Array<{ url: string; at: number }> = [];
  private timers = new Map<string, ReturnType<typeof setTimeout>>();
  private recheck: ReturnType<typeof setInterval> | null = null;

  constructor(readonly ctx: CrewFeatureContext, readonly platform: ShellPlatform) {
    this.log = new ShellLog(() => this.save("log.json", () => this.log.list()));
    this.notifier = new CrewNotifier({
      settings: () => this.settings,
      rule: (chat) => this.extension(chat).notify ?? "all",
      visible: (chat) => this.platform.windowFocused() && same(this.visibleChat, chat),
      show: (banner, onClick) => this.platform.showNotification(banner, onClick),
      open: (chat) => this.openChat(chat),
      changed: () => { this.save("feed.json", () => this.notifier.feed().reverse()); this.changed(); },
    });
    this.vault = new SecretVault(join(ctx.dataDir, "vault.json"), platform.encryption);
    this.logins = new LoginVault(join(ctx.dataDir, "logins.json"), platform.encryption);
    this.keepAwake = new KeepAwake((on) => { platform.keepAwake(on); this.log.add("info", "power", on ? "Keeping the computer awake while bots work." : "Released the keep-awake hold."); });
  }

  // ---- Lifecycle ----

  async start(): Promise<void> {
    this.settings = normalizedSettings(await this.ctx.readJson("settings.json", null));
    this.ledger.load(await this.ctx.readJson("ledger.json", null));
    this.notifier.load(await this.ctx.readJson("feed.json", []));
    this.log.load(await this.ctx.readJson("log.json", []));
    await this.migratePause();
    this.announced = new Set(await this.ctx.readJson<string[]>("caps.json", []));
    // Existing crews skip first-run setup.
    if (this.settings.onboardedAt === null && (this.ctx.roster().bots.length > 0 || this.platform.onboardingOff)) await this.saveSettings({ ...this.settings, onboardedAt: Date.now() });
    this.platform.onPowerChange(() => { this.updatePower(); this.changed(); });
    this.platform.onWindowFocus(() => { if (this.visibleChat) this.notifier.markRead(this.visibleChat); });
    if (this.platform.loginSupported()) this.platform.setOpenAtLogin(this.settings.startup.openAtLogin);
    // Caps reset with time: the queue looks again every minute.
    this.recheck = setInterval(() => { this.release(); this.refreshShell(); }, RECHECK_MS);
    this.recheck.unref?.();
    this.refreshShell();
    this.log.add("info", "app", `Crew started (${this.platform.about().version}).`);
  }
  stop(): void {
    if (this.recheck) clearInterval(this.recheck);
    for (const timer of this.timers.values()) clearTimeout(timer);
    this.notifier.closeAll();
    this.platform.setTray(null, () => {});
    this.platform.keepAwake(false);
  }

  // ---- Text ----

  get locale(): LocaleCode { return resolveLocale(this.settings.language, this.platform.systemLocale()); }
  t(key: string, vars?: Vars): string { return translate(this.locale, key, vars); }

  // ---- Persistence ----

  private save(file: string, value: () => unknown, delay = 400): void {
    clearTimeout(this.timers.get(file));
    this.timers.set(file, setTimeout(() => {
      this.timers.delete(file);
      void this.ctx.writeJson(file, value()).catch((error: Error) => this.ctx.emit("problem", error.message));
    }, delay));
  }
  private async saveSettings(next: ShellSettings): Promise<void> {
    await this.ctx.writeJson("settings.json", next);
    this.settings = next;
  }
  /** Tells the renderer to read the status again, and redraws the tray. */
  changed(): void {
    this.ctx.emit("changed");
    this.refreshShell();
  }

  // ---- Roster helpers ----

  private record(chat: CrewChat): CrewBot | CrewChannel | undefined {
    const roster = this.ctx.roster();
    return chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.channels.find((channel) => channel.id === chat.id);
  }
  extension(chat: CrewChat): ShellExtension { return extensionOf(this.record(chat)?.extensions.shell); }
  private async setExtension(chat: CrewChat, change: (value: ShellExtension) => ShellExtension): Promise<void> {
    if (!this.record(chat)) throw new Error(chat.kind === "bot" ? "This bot no longer exists." : "This channel no longer exists.");
    const next = change(this.extension(chat));
    await this.ctx.setExtension(chat, Object.keys(next).length ? next : undefined);
  }
  private nameOf(chat: CrewChat): string { return this.record(chat)?.name ?? this.t("shell.someone"); }
  private botName(id: string): string { return this.ctx.roster().bots.find((bot) => bot.id === id)?.name ?? this.t("shell.removedBot"); }

  // ---- Pausing, caps and waiting messages ----
  // The one pause state is the roster's (a bot's `paused` flag, Pause every bot); waiting messages are
  // the run scheduler's queue. The shell adds spend caps (`capped`, reason "cap" in that queue).

  private bot(botId: string): CrewBot | undefined { return this.ctx.roster().bots.find((bot) => bot.id === botId); }
  /** Every active bot is paused (Pause every bot). */
  private allPaused(): boolean {
    const active = this.ctx.roster().bots.filter((bot) => bot.archivedAt === null);
    return active.length > 0 && active.every((bot) => bot.paused);
  }
  /** Why the bot may not start new work now, or null. */
  holdReasonFor(botId: string, now = Date.now()): HoldReason | null {
    if (this.bot(botId)?.paused) return this.allPaused() && this.ctx.roster().bots.filter((bot) => bot.archivedAt === null).length > 1 ? "all-paused" : "paused";
    return this.capReasonFor(botId, now);
  }
  private capReasonFor(botId: string, now = Date.now()): HoldReason | null {
    const cap = this.extension({ kind: "bot", id: botId }).cap;
    if (cap && this.ledger.capStatus(botId, cap, now).reached) return "cap";
    if (this.settings.appCap && this.ledger.capStatus(null, this.settings.appCap, now).reached) return "app-cap";
    return null;
  }
  /** Why a channel may not start new work now (its own cap), or null. */
  channelHoldReason(channelId: string, now = Date.now()): HoldReason | null {
    const cap = this.extension({ kind: "channel", id: channelId }).cap;
    return cap && this.ledger.channelCapStatus(channelId, cap, now).reached ? "channel-cap" : null;
  }
  /**
   * Why a new message to this bot or channel would be held now, with the cap behind it: what other
   * features (automations) read to skip a due run instead of queueing it behind the hold.
   */
  holdFor(chat: CrewChat, now = Date.now()): ChatHold | null {
    const record = this.record(chat);
    if (!record) return null;
    const botId = chat.kind === "bot" ? chat.id : (record as CrewChannel).leadId;
    const reason = this.holdReasonFor(botId, now) ?? (chat.kind === "channel" ? this.channelHoldReason(chat.id, now) : null);
    if (!reason) return null;
    const cap = reason === "cap" ? this.extension({ kind: "bot", id: botId }).cap
      : reason === "app-cap" ? this.settings.appCap : reason === "channel-cap" ? this.extension(chat).cap : null;
    if (!cap) return { reason };
    const status = reason === "channel-cap" ? this.ledger.channelCapStatus(chat.id, cap, now) : this.ledger.capStatus(reason === "cap" ? botId : null, cap, now);
    return { reason, cap: { credits: cap.credits, period: cap.period, resetsAt: status.resetsAt } };
  }
  /** True when a spend cap (the answering bot's, the app's, or its channel's) keeps this message waiting in the run scheduler's queue. */
  capped(plan: CrewRunPlan): boolean {
    // "Unattended only": the person's own message goes even over a cap; routines and hand-offs wait.
    if (this.settings.capStops === "unattended" && plan.origin === "person") return false;
    return (this.capReasonFor(plan.speaker.id) ?? (plan.chat.kind === "channel" ? this.channelHoldReason(plan.chat.id) : null)) !== null;
  }
  /** A run is about to start for this plan: who answers its conversation (for notices, approvals and Stop). */
  planned(plan: CrewRunPlan): void {
    this.speakers.set(plan.conversationId, plan.speaker.id);
  }
  /** Messages waiting for a paused or capped bot, from the run scheduler's queue. */
  private held(): HeldMessage[] {
    return this.ctx.app.queue.list().flatMap((item) => {
      if (item.reason !== "paused" && item.reason !== "cap") return [];
      const chat = item.chat.kind === "channel" ? { kind: "channel" as const, id: item.chat.id } : { kind: "bot" as const, id: item.chat.id };
      const reason = this.holdReasonFor(item.botId) ?? (chat.kind === "channel" ? this.channelHoldReason(chat.id) : null) ?? (item.reason === "cap" ? "cap" : "paused");
      return [{ id: item.id, chat, botId: item.botId, prompt: item.prompt, at: item.since, reason, ...(item.skill ? { skill: item.skill } : {}) }];
    });
  }
  /** Something that keeps messages waiting changed (a cap was raised or reset): the queue starts what it can. */
  release(): void { this.ctx.app.queue.wake(); }
  async discardHeld(id: unknown): Promise<void> {
    if (typeof id !== "string") throw new Error("Choose a waiting message.");
    await this.ctx.app.queue.cancel(id);
    this.changed();
  }
  /**
   * Moves an older version's own pause and held messages into the one pause state and queue, once:
   * `extensions.shell.paused` becomes the bot's paused flag, the saved Pause every bot pauses every
   * bot, and `held.json` joins the run scheduler's queue.
   */
  private async migratePause(): Promise<void> {
    for (const bot of this.ctx.roster().bots) {
      if (extensionOf(bot.extensions.shell).paused !== true) continue;
      await this.ctx.app.pause.bot(bot.id, true);
      await this.setExtension({ kind: "bot", id: bot.id }, (value) => { const next = { ...value }; delete next.paused; return next; });
    }
    if (this.settings.pausedAll) {
      await this.ctx.app.pause.all(true);
      await this.saveSettings({ ...this.settings, pausedAll: false });
    }
    const held = await this.ctx.readJson<HeldMessage[] | null>("held.json", null);
    if (held === null) return;
    const roster = this.ctx.roster();
    const items = (Array.isArray(held) ? held : []).flatMap((entry) => {
      const record = entry?.chat?.kind === "bot" ? roster.bots.find((bot) => bot.id === entry.chat.id) : roster.channels.find((channel) => channel.id === entry?.chat?.id);
      if (!record || typeof entry.prompt !== "string" || typeof entry.botId !== "string") return [];
      return [{ id: typeof entry.id === "string" ? entry.id : randomUUID(), chat: { kind: entry.chat.kind, id: entry.chat.id }, conversationId: record.conversationId, botId: entry.botId,
        prompt: entry.prompt, ...(entry.skill ? { skill: entry.skill } : {}), reason: entry.reason === "paused" || entry.reason === "all-paused" ? "paused" as const : "cap" as const,
        since: Number.isFinite(entry.at) ? entry.at : Date.now() }];
    });
    if (items.length) await this.ctx.app.queue.adopt(items);
    await this.ctx.writeJson("held.json", null);
  }
  private async stopBot(botId: string): Promise<number> {
    const roster = this.ctx.roster();
    const conversations = new Set<string>();
    const bot = roster.bots.find((entry) => entry.id === botId);
    if (bot) conversations.add(bot.conversationId);
    for (const [conversation, speaker] of this.speakers) if (speaker === botId) conversations.add(conversation);
    const working = this.platform.working().filter((id) => conversations.has(id));
    await Promise.all(working.map((id) => this.platform.stop(id)));
    return working.length;
  }
  /** Pauses a bot (the roster's one pause): stops what it is doing; its messages wait until it is resumed. Resolves to how many runs stopped. */
  async setPaused(botId: unknown, paused: unknown): Promise<number> {
    if (typeof botId !== "string" || typeof paused !== "boolean") throw new Error("Choose a bot to pause or resume.");
    if (!this.bot(botId)) throw new Error("This bot no longer exists.");
    const stopped = paused ? await this.stopBot(botId) : 0;
    await this.ctx.app.pause.bot(botId, paused);
    this.log.add("info", "pause", `${paused ? "Paused" : "Resumed"} ${this.botName(botId)}.`);
    recordDecision({ kind: paused ? "pause" : "resume", botId });
    this.changed();
    return stopped;
  }
  /** Stop all work (the tray): every Crew run stops now; no bot is paused, and waiting messages stay. */
  async stopAll(): Promise<number> {
    const roster = this.ctx.roster();
    const crew = new Set([...roster.bots.flatMap((bot) => [bot.conversationId, ...bot.threads]), ...roster.channels.map((channel) => channel.conversationId), ...this.speakers.keys()]);
    const working = this.platform.working().filter((id) => crew.has(id));
    await Promise.all(working.map((id) => this.platform.stop(id, CREW_STOP_ALL_GRACE_MS)));
    this.log.add("info", "pause", `Stopped all work (${working.length}).`);
    return working.length;
  }
  /** Pause every bot (the roster's `pauseAll`), from settings, the tray or a menu. */
  async setPausedAll(paused: unknown): Promise<number> {
    if (typeof paused !== "boolean") throw new Error("Invalid pause.");
    let stopped = 0;
    if (paused) {
      const crew = new Set([...this.ctx.roster().bots.map((bot) => bot.conversationId), ...this.ctx.roster().channels.map((channel) => channel.conversationId)]);
      const working = this.platform.working().filter((id) => crew.has(id));
      await Promise.all(working.map((id) => this.platform.stop(id)));
      stopped = working.length;
    }
    await this.ctx.app.pause.all(paused);
    this.log.add("info", "pause", paused ? "Paused every bot." : "Resumed every bot.");
    recordDecision({ kind: paused ? "pause" : "resume" });
    this.changed();
    return stopped;
  }
  async setBotCap(botId: unknown, cap: unknown): Promise<void> {
    if (typeof botId !== "string") throw new Error("Choose a bot.");
    const checked = checkedCap(cap);
    await this.setExtension({ kind: "bot", id: botId }, (value) => { const next = { ...value }; if (checked) next.cap = checked; else delete next.cap; return next; });
    this.log.add("info", "cap", checked ? `${this.botName(botId)}: cap set to ${checked.credits} credits a ${checked.period}.` : `${this.botName(botId)}: cap removed.`);
    this.release();
    this.changed();
  }
  async setChannelCap(channelId: unknown, cap: unknown): Promise<void> {
    if (typeof channelId !== "string") throw new Error("Choose a channel.");
    const checked = checkedCap(cap);
    await this.setExtension({ kind: "channel", id: channelId }, (value) => { const next = { ...value }; if (checked) next.cap = checked; else delete next.cap; return next; });
    this.log.add("info", "cap", checked ? `${this.nameOf({ kind: "channel", id: channelId })}: cap set to ${checked.credits} credits a ${checked.period}.` : `${this.nameOf({ kind: "channel", id: channelId })}: cap removed.`);
    this.release();
    this.changed();
  }
  /** Standing words for a run: teammates the answering bot must not hand work to now. */
  teammateNotes(plan: CrewRunPlan): string | undefined {
    const held = plan.teammates.flatMap((bot) => {
      const reason = this.holdReasonFor(bot.id);
      return reason ? [`${crewAgentName(bot)} (${reason === "cap" || reason === "app-cap" ? "at its spend cap" : "paused"})`] : [];
    });
    return held.length ? `These teammates take no new work right now; do not hand them tasks and do not work around it: ${held.join(", ")}.` : undefined;
  }
  async setNotifyRule(chat: unknown, rule: unknown): Promise<void> {
    const target = chat as CrewChat;
    if (!target || (target.kind !== "bot" && target.kind !== "channel") || typeof target.id !== "string") throw new Error("Choose a bot or a channel.");
    if (!notifyRules.includes(rule as NotifyRule)) throw new Error("Choose when it notifies you.");
    await this.setExtension(target, (value) => { const next = { ...value }; if (rule === "all") delete next.notify; else next.notify = rule as NotifyRule; return next; });
    this.changed();
  }
  async changeSettings(change: unknown): Promise<ShellSettings> {
    const before = this.settings;
    const next = applyChange(before, change);
    if ((change as Record<string, unknown>).pausedAll !== undefined) { await this.setPausedAll(next.pausedAll); return { ...this.settings, pausedAll: this.allPaused() }; }
    await this.saveSettings(next);
    if (next.startup.openAtLogin !== before.startup.openAtLogin && this.platform.loginSupported()) this.platform.setOpenAtLogin(next.startup.openAtLogin);
    if (JSON.stringify(next.appCap) !== JSON.stringify(before.appCap) || next.capStops !== before.capStops) this.release();
    this.changed();
    return this.settings;
  }

  /** A spend cap was crossed by this charge: tell the person once per cap and window. */
  private checkCaps(botId: string, channelId?: string): void {
    const now = Date.now();
    const announce = (key: string, notice: CrewNotice, line: string) => {
      if (this.announced.has(key)) return;
      this.announced.add(key);
      this.save("caps.json", () => [...this.announced].slice(-500));
      this.log.add("warn", "cap", line);
      recordDecision({ kind: "cap", ...key.startsWith("bot:") ? { botId } : {}, ...key.startsWith("channel:") && channelId ? { channelId } : {} });
      this.notifier.notify(notice);
    };
    const cap = this.extension({ kind: "bot", id: botId }).cap;
    if (cap) {
      const status = this.ledger.capStatus(botId, cap, now);
      if (status.reached) announce(`bot:${botId}:${cap.period}:${status.resetsAt ?? 0}:${cap.credits}`, { kind: "spend", chat: { kind: "bot", id: botId }, title: this.t("notice.capTitle", { name: this.botName(botId) }), body: this.capLine(cap) }, `${this.botName(botId)} reached its cap.`);
    }
    const channelCap = channelId ? this.extension({ kind: "channel", id: channelId }).cap : undefined;
    if (channelId && channelCap) {
      const status = this.ledger.channelCapStatus(channelId, channelCap, now);
      if (status.reached) announce(`channel:${channelId}:${channelCap.period}:${status.resetsAt ?? 0}:${channelCap.credits}`, { kind: "spend", chat: { kind: "channel", id: channelId }, title: this.t("notice.capTitle", { name: this.nameOf({ kind: "channel", id: channelId }) }), body: this.capLine(channelCap) }, `${this.nameOf({ kind: "channel", id: channelId })} reached its cap.`);
    }
    const app = this.settings.appCap;
    if (app) {
      const status = this.ledger.capStatus(null, app, now);
      if (status.reached) announce(`app:${app.period}:${status.resetsAt ?? 0}:${app.credits}`, { kind: "spend", title: this.t("notice.appCapTitle"), body: this.capLine(app) }, "Every bot reached the app's cap.");
    }
  }
  private capLine(cap: SpendCap): string {
    return this.t(`notice.capBody.${cap.period}`, { credits: cap.credits });
  }

  // ---- Runs ----

  /** Every app event passes here first (index.ts taps the window's event stream). */
  observe(event: DesktopEvent): void {
    switch (event.type) {
      case "events": this.runEvents(event.conversationId, event.runId, event.events); break;
      case "tool-review": this.approvalsChanged(); break;
      case "state": this.updatePower(); this.refreshShell(); break;
      // A pause (the roster's flags) or a waiting message (the scheduler's queue) changes what the status shows.
      case "crew-roster": case "crew-queue": this.changed(); break;
      case "error": this.log.add("error", "app", event.message); break;
      default: break;
    }
  }
  runStarted(chat: CrewChat, conversationId: string, runId: string): void {
    const botId = this.speakers.get(conversationId) ?? (chat.kind === "bot" ? chat.id : (this.record(chat) as CrewChannel | undefined)?.leadId ?? chat.id);
    this.speakers.set(conversationId, botId);
    this.ledger.begin({ runId, conversationId, chat, botId, startedAt: Date.now() });
    this.save("ledger.json", () => this.ledger.data());
    this.updatePower();
  }
  private runEvents(conversationId: string, runId: string, events: RunEvent[]): void {
    let charged = false;
    for (const event of events) {
      // The reply's opening is what its banner says (bannerText), so the start of the last text is kept.
      if (event.type === "text") this.runText.set(runId, `${this.runText.get(runId) ?? ""}${event.delta}`.slice(0, 4000));
      else if (event.type === "tool_start") {
        this.runText.delete(runId);
        // GP-06: a card that waits for the person (a login, a secret, a sign-in, a message) is a needs-you notice.
        const ask = cardAsk(event.name, event.args);
        const chat = ask === null ? null : this.ctx.chatFor(conversationId);
        if (chat && ask !== null) {
          this.asked.add(runId);
          this.notifier.notify({ kind: "needs-you", chat, title: this.t("notice.needsYouTitle", { name: this.speakerName(chat, conversationId) }), body: ask || this.t("notice.needsYouBody") });
        }
      }
      else if (event.type === "turn") charged = this.ledger.charge(runId, event.costUsd, event.model, undefined, true, event.inputTokens + event.cachedInputTokens + event.outputTokens) || charged;
      else if (event.type === "tool_end" && event.spend?.length) {
        // A teammate's delegated work is charged to the teammate, not to the bot that handed it over.
        const bots = this.ctx.roster().bots;
        for (const part of event.spend) {
          const teammate = part.agent ? bots.find((bot) => crewAgentName(bot) === part.agent) : undefined;
          if (this.ledger.charge(runId, part.costUsd, part.model, teammate?.id, false)) { charged = true; if (teammate) this.checkCaps(teammate.id); }
        }
      }
      else if (event.type === "question") {
        this.asked.add(runId);
        const chat = this.ctx.chatFor(conversationId);
        if (chat) this.notifier.notify({ kind: "needs-you", chat, title: this.t("notice.questionTitle", { name: this.speakerName(chat, conversationId) }), body: event.question });
      }
    }
    if (charged) {
      const run = this.ledger.run(runId);
      if (run) this.checkCaps(run.botId, run.chat.kind === "channel" ? run.chat.id : undefined);
      this.save("ledger.json", () => this.ledger.data());
      this.ctx.emit("changed");
    }
  }
  private speakerName(chat: CrewChat, conversationId: string): string {
    if (chat.kind === "bot") return this.nameOf(chat);
    const speaker = this.speakers.get(conversationId);
    return speaker ? `${this.nameOf(chat)} · ${this.botName(speaker)}` : this.nameOf(chat);
  }
  private notificationState: ShellStatus["notificationState"] = "unknown";
  private notificationProblem: string | null = null;
  /** Send test: a banner, and what the system said (GP-06). Without the platform's test, a banner raised counts as shown. */
  async testNotification(): Promise<NotificationTest> {
    const banner = { title: this.t("notice.testTitle"), body: this.t("notice.testBody"), silent: !this.settings.notifications.sound };
    const result: NotificationTest = this.platform.testNotification ? await this.platform.testNotification(banner)
      : this.platform.showNotification(banner, () => this.platform.showWindow()) ? { shown: true } : { shown: false, reason: "unsupported" };
    this.notificationState = result.shown ? "on" : "blocked";
    this.notificationProblem = result.shown ? null : result.error ?? null;
    this.changed();
    return result;
  }
  claimRunNotice(runId: string): void {
    this.claimedNotices.add(runId);
    // A claim for a run that never ends here is dropped after a day, so the set stays small.
    setTimeout(() => this.claimedNotices.delete(runId), 86_400_000).unref?.();
  }
  runEnded(chat: CrewChat, conversationId: string, runId: string, status: RunEndStatus): void {
    const record: RunRecord | undefined = this.ledger.end(runId, status, Date.now());
    this.save("ledger.json", () => this.ledger.data());
    const reply = (this.runText.get(runId) ?? "").trim();
    const summary = bannerText(reply);
    const asked = this.asked.has(runId);
    this.runText.delete(runId); this.asked.delete(runId);
    const title = this.speakerName(chat, conversationId);
    if (this.claimedNotices.delete(runId)) { /* announced by the feature that started it */ }
    // A reply that calls on the person ("@you") needs them, whatever else it says.
    else if (status === "complete" && !asked && /(^|\W)@you\b/i.test(reply)) this.notifier.notify({ kind: "needs-you", chat, title: this.t("notice.needsYouTitle", { name: title }), body: summary });
    else if (status === "complete" && !asked) this.notifier.notify({ kind: "done", chat, title, body: summary });
    else if (status === "error" || status === "limit") this.notifier.notify({ kind: "failed", chat, title: this.t("notice.failedTitle", { name: title }), body: this.t(status === "limit" ? "notice.limitBody" : "notice.failedBody") });
    if (status === "error") this.log.add("error", "run", `A run of ${this.nameOf(chat)} ended with an error.`);
    if (record) this.checkCaps(record.botId, record.chat.kind === "channel" ? record.chat.id : undefined);
    this.updatePower();
    // A cap this run crossed or a reset may change what waits; the scheduler starts the rest itself.
    setTimeout(() => this.release(), 50);
    this.refreshShell();
  }
  private approvalsChanged(): void {
    const approvals = this.platform.approvals();
    for (const approval of approvals) {
      if (this.seenApprovals.has(approval.id)) continue;
      this.seenApprovals.add(approval.id);
      const chat = this.ctx.chatFor(approval.conversationId);
      if (chat) this.notifier.notify({ kind: "needs-you", chat, title: this.t("notice.approvalTitle", { name: this.speakerName(chat, approval.conversationId) }), body: this.t("notice.approvalBody", { action: approvalPhrase((key, vars) => this.t(key, vars), approval) }) });
    }
    const live = new Set(approvals.map((approval) => approval.id));
    for (const id of this.seenApprovals) if (!live.has(id)) this.seenApprovals.delete(id);
    this.refreshShell();
  }
  private updatePower(): void {
    const crew = new Set([...this.ctx.roster().bots.map((bot) => bot.conversationId), ...this.ctx.roster().channels.map((channel) => channel.conversationId)]);
    this.keepAwake.update({ working: this.platform.working().filter((id) => crew.has(id)).length, enabled: this.settings.power.keepAwake, onBattery: this.platform.onBattery(), allowOnBattery: this.settings.power.onBattery });
  }

  // ---- Window, badge, tray ----

  /** The renderer shows this chat (or none). */
  focus(chat: unknown): void {
    const value = chat as CrewChat | null;
    this.visibleChat = value && (value.kind === "bot" || value.kind === "channel") && typeof value.id === "string" ? { kind: value.kind, id: value.id } : null;
    if (this.visibleChat && this.platform.windowFocused()) this.notifier.markRead(this.visibleChat);
    this.refreshShell();
  }
  unreadCount(): number {
    const roster = this.ctx.roster();
    return roster.bots.filter((bot) => bot.unread && !bot.hidden).length + roster.channels.filter((channel) => channel.unread).length;
  }
  private refreshTimer: ReturnType<typeof setTimeout> | null = null;
  /** Redraws the badge and the tray, at most every 150 ms. */
  refreshShell(): void {
    if (this.refreshTimer) return;
    this.refreshTimer = setTimeout(() => {
      this.refreshTimer = null;
      this.platform.setBadge(this.unreadCount());
      this.drawTray();
    }, 150);
  }
  private drawTray(): void {
    if (!this.settings.startup.tray) { this.platform.setTray(null, () => {}); return; }
    const roster = this.ctx.roster();
    const chats: Array<{ chat: CrewChat; name: string; conversationId: string; unread: boolean }> = [
      ...roster.bots.map((bot) => ({ chat: { kind: "bot" as const, id: bot.id }, name: bot.name, conversationId: bot.conversationId, unread: bot.unread && !bot.hidden })),
      ...roster.channels.map((channel) => ({ chat: { kind: "channel" as const, id: channel.id }, name: channel.name, conversationId: channel.conversationId, unread: channel.unread })),
    ];
    const working = new Set(this.platform.working());
    const needsYou = new Set(this.platform.approvals().map((approval) => approval.conversationId));
    const model = {
      working: chats.filter((entry) => working.has(entry.conversationId)), unread: chats.filter((entry) => entry.unread),
      needsYou: chats.filter((entry) => needsYou.has(entry.conversationId)).length, pausedAll: this.allPaused(),
      keepAwake: this.settings.power.keepAwake, openAtLogin: this.settings.startup.openAtLogin, loginSupported: this.platform.loginSupported(),
    };
    const t = (key: string, vars?: Vars) => this.t(key, vars);
    this.platform.setTray({ items: trayMenu(model, t), tooltip: trayTooltip(model, t), attention: model.needsYou > 0 || model.unread.length > 0 }, (action) => void this.trayAction(action));
  }
  async trayAction(action: TrayAction): Promise<void> {
    try {
      switch (action.kind) {
        case "open": this.platform.showWindow(); break;
        case "chat": this.openChat(action.chat); break;
        case "pause-all": await this.setPausedAll(action.paused); break;
        case "stop-all": await this.stopAll(); break;
        case "keep-awake": await this.changeSettings({ power: { keepAwake: action.on } }); this.updatePower(); break;
        case "open-at-login": await this.changeSettings({ startup: { openAtLogin: action.on } }); break;
        case "settings": this.platform.showWindow(); this.platform.emit({ type: "open-settings" }); break;
        case "quit": this.platform.quit(); break;
      }
    } catch (error) { this.log.add("error", "tray", (error as Error).message); }
  }
  /** Brings the window forward and opens a chat in it. */
  openChat(chat: CrewChat | null): void {
    this.platform.showWindow();
    if (chat) this.ctx.emit("open", chat);
  }

  // ---- Links ----

  /** A link from the system: opened now when the window is ready, else when it is (up to two minutes). */
  openLink(url: string): void {
    if (!parseCrewLink(url)) { this.log.add("warn", "link", "Ignored a link Crew does not understand."); return; }
    this.platform.showWindow();
    if (this.rendererReady) this.followLink(url);
    else this.pendingLinks.push({ url, at: Date.now() });
  }
  /** The window has loaded its bots: open the links that arrived before. */
  ready(): void {
    this.rendererReady = true;
    const now = Date.now();
    for (const link of this.pendingLinks.splice(0)) if (now - link.at <= LINK_WAIT_MS) this.followLink(link.url);
  }
  private followLink(url: string): void {
    const link = parseCrewLink(url);
    if (!link) return;
    const target = resolveCrewLink(link, this.ctx.roster(), (id) => this.ctx.chatFor(id));
    this.log.add("info", "link", `Opened a ${link.kind} link.`);
    if ("open" in target) this.ctx.emit("open", target.open);
    else if ("settings" in target) this.ctx.emit("settings", target.settings ?? null);
    // The window opens the import review or the app; a link never adds or runs anything itself.
    else if ("install" in target) this.ctx.emit("install", target.install);
    else if ("app" in target) this.ctx.emit("app", target.app);
    else {
      if (target.fallback) this.ctx.emit("open", target.fallback);
      this.ctx.emit("notice", this.t(target.fallback ? "link.threadGoneFallback" : target.problem, { name: target.fallback ? this.nameOf(target.fallback) : "" }));
    }
  }
  copyLink(chat: unknown): string {
    const value = chat as CrewChat;
    if (!value || (value.kind !== "bot" && value.kind !== "channel") || !this.record(value)) throw new Error("Choose a bot or a channel.");
    const link = linkFor(value);
    this.platform.copy(link);
    return link;
  }

  // ---- Status for the renderer ----

  status(): ShellStatus {
    const now = Date.now();
    const roster = this.ctx.roster();
    const spend = new Map(this.ledger.spendByBot(roster.bots.map((bot) => bot.id), now).map((entry) => [entry.botId, entry]));
    const bots: ShellStatus["bots"] = {};
    for (const bot of roster.bots) {
      const extension = this.extension({ kind: "bot", id: bot.id });
      bots[bot.id] = { paused: bot.paused, hold: this.holdReasonFor(bot.id, now), cap: extension.cap ? this.ledger.capStatus(bot.id, extension.cap, now) : null,
        notify: extension.notify ?? "all", spend: spend.get(bot.id)! };
    }
    const channels: ShellStatus["channels"] = {};
    for (const channel of roster.channels) {
      const extension = this.extension({ kind: "channel", id: channel.id });
      channels[channel.id] = { notify: extension.notify ?? "all", cap: extension.cap ? this.ledger.channelCapStatus(channel.id, extension.cap, now) : null, hold: this.channelHoldReason(channel.id, now) };
    }
    return {
      // Pause every bot is the roster's state; the setting mirrors it for the switch and the tray.
      settings: { ...this.settings, pausedAll: this.allPaused() }, locale: this.locale, systemLocale: this.platform.systemLocale(), bots, channels,
      appCap: this.settings.appCap ? this.ledger.capStatus(null, this.settings.appCap, now) : null,
      appSpend: { today: this.ledger.spent(null, periodStart("day", now)), month: this.ledger.spent(null, periodStart("month", now)), total: this.ledger.spent(null, 0) },
      held: this.held(), feedUnread: this.notifier.unreadCount(), notificationState: this.notificationState, notificationProblem: this.notificationProblem,
      keepingAwake: this.keepAwake.active, onBattery: this.platform.onBattery(), loginSupported: this.platform.loginSupported(),
      onboarding: { needed: this.settings.onboardedAt === null && roster.bots.length === 0 && !this.platform.onboardingOff, suggestedName: this.platform.systemUserName() },
    };
  }
  feed(): FeedEntry[] { return this.notifier.feed(); }

  async finishOnboarding(value: unknown): Promise<void> {
    const input = (value ?? {}) as { userName?: unknown; notifications?: unknown; openAtLogin?: unknown; keepAwake?: unknown };
    const change: Record<string, unknown> = {};
    if (typeof input.userName === "string") change.userName = input.userName;
    if (typeof input.notifications === "boolean") change.notifications = { enabled: input.notifications };
    if (typeof input.openAtLogin === "boolean") change.startup = { openAtLogin: input.openAtLogin };
    if (typeof input.keepAwake === "boolean") change.power = { keepAwake: input.keepAwake };
    const next = applyChange(this.settings, change);
    await this.saveSettings({ ...next, onboardedAt: Date.now() });
    if (this.platform.loginSupported()) this.platform.setOpenAtLogin(next.startup.openAtLogin);
    this.log.add("info", "onboarding", "First-run setup finished.");
    this.changed();
  }

  // ---- Diagnostics ----

  async diagnostics(): Promise<Record<string, unknown>> {
    const slots = this.platform.slots();
    return diagnosticsBundle({
      app: { ...this.platform.about(), locale: this.locale }, settings: this.settings, roster: this.ctx.roster(), runs: this.ledger.recent(200), slots,
      held: this.held().length, secrets: (await this.vault.list()).length, log: this.log.list(), power: { keepingAwake: this.keepAwake.active, onBattery: this.platform.onBattery() },
    });
  }
  async exportDiagnostics(): Promise<string | null> {
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    const path = await this.platform.chooseSavePath(`crew-diagnostics-${stamp}.json`, [{ name: "JSON", extensions: ["json"] }]);
    if (!path) return null;
    const { writeFile } = await import("node:fs/promises");
    await writeFile(path, `${JSON.stringify(await this.diagnostics(), null, 2)}\n`, { mode: 0o600 });
    this.log.add("info", "diagnostics", "Exported a diagnostics file.");
    return path;
  }
  /** The run list as a CSV file: every run, or the runs that started in `[since, until)`. */
  async exportSpend(since = 0, until = Number.POSITIVE_INFINITY): Promise<string | null> {
    const path = await this.platform.chooseSavePath("crew-spending.csv", [{ name: "CSV", extensions: ["csv"] }]);
    if (!path) return null;
    const { writeFile } = await import("node:fs/promises");
    await writeFile(path, this.ledger.csv((id) => this.botName(id), since, until), { mode: 0o600 });
    return path;
  }
}
