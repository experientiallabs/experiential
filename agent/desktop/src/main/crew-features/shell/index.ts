import { readFile } from "node:fs/promises";
import { dirname } from "node:path";
import { appTools } from "./app-tools.js";
import { listBugReports, reportPath, type BugReport } from "./reports.js";
import type { CrewChat } from "../../../shared.js";
import { defineCrewFeature, type CrewFeatureContext } from "../types.js";
import { CrewShell, type ChatHold, type HeldMessage, type ShellStatus } from "./core.js";
import type { LogEntry } from "./diagnostics.js";
import type { RunRecord } from "./ledger.js";
import type { CrewNotice, FeedEntry } from "./notifications.js";
import { hasShellPlatform, shellPlatform, type NotificationTest } from "./platform.js";
import { runWithSecrets } from "./run-command.js";
import type { NotifyRule, ShellSettings, SpendCap } from "./settings.js";
import type { SecretDraft, SecretInfo } from "./vault.js";
import { LoginRequests, type LoginRequest } from "./login-requests.js";
import type { LoginDraft, LoginInfo } from "./logins.js";

export type { LoginDraft, LoginInfo, LoginRequest };
export type { NotificationTest };
export type { HeldMessage, ShellStatus, FeedEntry, LogEntry, RunRecord, SecretInfo, SecretDraft, ShellSettings, SpendCap, NotifyRule, CrewNotice };

/** What Crew's settings, onboarding and shell controls call in the host. */
export interface ShellApi {
  status(): Promise<ShellStatus>;
  change(change: Partial<ShellSettings>): Promise<ShellSettings>;
  feed(): Promise<FeedEntry[]>;
  openNotice(id: string): Promise<void>;
  markAllRead(): Promise<void>;
  clearFeed(): Promise<void>;
  /** Raises a test banner and says what the system answered within 8 seconds; the status's `notificationState` follows. */
  testNotification(): Promise<NotificationTest>;
  openNotificationSettings(): Promise<void>;
  setPaused(botId: string, paused: boolean): Promise<number>;
  setPausedAll(paused: boolean): Promise<number>;
  setCap(botId: string, cap: SpendCap | null): Promise<void>;
  setChannelCap(channelId: string, cap: SpendCap | null): Promise<void>;
  setNotify(chat: CrewChat, rule: NotifyRule): Promise<void>;
  discardHeld(id: string): Promise<void>;
  focus(chat: CrewChat | null): Promise<void>;
  ready(): Promise<void>;
  copyLink(chat: CrewChat): Promise<string>;
  runs(limit: number): Promise<RunRecord[]>;
  /** Saves the run list as CSV: every run, or those that started in `[since, until)`. */
  exportSpend(since?: number, until?: number): Promise<string | null>;
  /** Runs that started in `[since, until)`, newest first, for the Usage page's period. */
  runsBetween(since: number, until: number): Promise<RunRecord[]>;
  secrets(): Promise<SecretInfo[]>;
  saveSecret(draft: SecretDraft): Promise<SecretInfo>;
  removeSecret(name: string): Promise<void>;
  importEnv(): Promise<number | null>;
  log(): Promise<LogEntry[]>;
  clearLog(): Promise<void>;
  diagnostics(): Promise<Record<string, unknown>>;
  exportDiagnostics(): Promise<string | null>;
  copyDiagnostics(): Promise<void>;
  openDataFolder(): Promise<void>;
  /** Bug reports bots saved on this computer (report_bug), newest first. */
  bugReports(): Promise<BugReport[]>;
  /** Shows one bug report in the system's file manager. */
  revealBugReport(name: string): Promise<void>;
  finishOnboarding(input: { userName?: string; notifications?: boolean; openAtLogin?: boolean; keepAwake?: boolean }): Promise<void>;
  /** 1Password and Bitwarden: installed, signed in, unlocked. */
  passwordManagers(): Promise<import("./password-managers.js").ManagerStatus[]>;
  unlockBitwarden(password: string): Promise<import("./password-managers.js").ManagerStatus>;
  /** 1Password's vaults, a vault's items or an item's fields, by name (no values). */
  listOnePassword(vault?: string, item?: string): Promise<string[]>;
  lockBitwarden(): Promise<void>;
  /** Saved website logins, without passwords or 2FA keys. */
  logins(): Promise<LoginInfo[]>;
  saveLogin(draft: LoginDraft): Promise<LoginInfo>;
  removeLogin(id: string): Promise<void>;
  removeLoginTotp(id: string): Promise<LoginInfo>;
  /** Bots' requests to save a login, waiting on a card in this chat. */
  loginRequests(conversationId: string): Promise<LoginRequest[]>;
  /** Every waiting login request, for the Inbox's Sign-ins. */
  allLoginRequests(): Promise<LoginRequest[]>;
  answerLoginRequest(id: string, draft: { username?: string; password: string; totpKey?: string; exactHost?: boolean }): Promise<LoginInfo>;
  declineLoginRequest(id: string): Promise<void>;
}

let instance: CrewShell | null = null;
function shell(): CrewShell {
  if (!instance) throw new Error("Crew's app settings are not available in this window.");
  return instance;
}
/** Login cards in chats; they save into the running shell's login vault. */
const loginRequests = new LoginRequests(() => shell().logins, (conversationId) => instance?.ctx.emit("login-requests", { conversationId }));

/** The running shell, for the app's own wiring (index.ts) and other Crew features. Null before it starts. */
export function runningShell(): CrewShell | null { return instance; }

/**
 * Tells the person something through Crew's one notification path: the bot's and the app's rules,
 * one banner per bot, the feed, and a click that opens the chat. Other Crew features call this.
 */
export function notifyCrew(notice: CrewNotice): FeedEntry | null {
  return instance?.notifier.notify(notice) ?? null;
}

/**
 * B10: another feature tells the person how this run ended (the automations engine names the
 * routine), so the shell's own done or failed notice for it is skipped: one banner, one feed entry.
 */
export function claimRunNotice(runId: string): void {
  instance?.claimRunNotice(runId);
}

/**
 * Why a new message to this bot or channel would be held now (paused, or over a usage cap), or null.
 * Other Crew features call this, as they call `notifyCrew`; null before the shell starts.
 */
export function crewHoldFor(chat: CrewChat): ChatHold | null {
  return instance?.holdFor(chat) ?? null;
}

const chatOf = (value: unknown): CrewChat => {
  const chat = value as CrewChat;
  if (!chat || (chat.kind !== "bot" && chat.kind !== "channel") || typeof chat.id !== "string") throw new Error("Choose a bot or a channel.");
  return { kind: chat.kind, id: chat.id };
};
const credits = (value: number) => Math.round(value * 100) / 100;

export const shellFeature = defineCrewFeature<ShellApi>({
  id: "shell",
  title: "Crew",
  handlers: {
    status: () => shell().status(),
    change: (_ctx, change) => shell().changeSettings(change),
    feed: () => shell().feed(),
    openNotice: (_ctx, id) => { if (typeof id === "string") shell().notifier.open(id); },
    markAllRead: () => shell().notifier.markAllRead(),
    clearFeed: () => shell().notifier.clear(),
    testNotification: () => shell().testNotification(),
    openNotificationSettings: () => shell().platform.openSystemNotificationSettings(),
    setPaused: (_ctx, botId, paused) => shell().setPaused(botId, paused),
    setPausedAll: (_ctx, paused) => shell().setPausedAll(paused),
    setCap: (_ctx, botId, cap) => shell().setBotCap(botId, cap),
    setChannelCap: (_ctx, channelId, cap) => shell().setChannelCap(channelId, cap),
    setNotify: (_ctx, chat, rule) => shell().setNotifyRule(chat, rule),
    discardHeld: (_ctx, id) => shell().discardHeld(id),
    focus: (_ctx, chat) => shell().focus(chat),
    ready: () => shell().ready(),
    copyLink: (_ctx, chat) => shell().copyLink(chatOf(chat)),
    runs: (_ctx, limit) => shell().ledger.recent(typeof limit === "number" && limit > 0 ? Math.min(limit, 500) : 50),
    exportSpend: (_ctx, since, until) => shell().exportSpend(typeof since === "number" ? since : 0, typeof until === "number" ? until : Number.POSITIVE_INFINITY),
    runsBetween: (_ctx, since, until) => {
      if (typeof since !== "number" || typeof until !== "number" || !(since <= until)) throw new Error("Choose a period.");
      return shell().ledger.between(since, until);
    },
    secrets: () => shell().vault.list(),
    saveSecret: async (_ctx, draft) => { const info = await shell().vault.save(draft); shell().log.add("info", "vault", `Saved secret ${info.name}.`); return info; },
    removeSecret: async (_ctx, name) => { await shell().vault.remove(name); shell().log.add("info", "vault", "Removed a secret."); },
    importEnv: async () => {
      const s = shell();
      const path = await s.platform.chooseOpenPath([{ name: "Environment file", extensions: ["env", "txt"] }]);
      if (!path) return null;
      const text = await readFile(path, "utf8");
      if (text.length > 1_000_000) throw new Error("This file is too large to import.");
      const count = await s.vault.importEnv(text);
      s.log.add("info", "vault", `Imported ${count} secrets from a .env file.`);
      return count;
    },
    log: () => shell().log.list(),
    clearLog: () => shell().log.clear(),
    diagnostics: () => shell().diagnostics(),
    exportDiagnostics: () => shell().exportDiagnostics(),
    copyDiagnostics: async () => shell().platform.copy(JSON.stringify(await shell().diagnostics(), null, 2)),
    openDataFolder: (ctx) => shell().platform.openPath(ctx.dataDir),
    bugReports: (ctx) => listBugReports(ctx.dataDir),
    revealBugReport: async (ctx, name) => {
      const path = reportPath(ctx.dataDir, name);
      const platform = shell().platform;
      if (platform.revealPath) platform.revealPath(path); else await platform.openPath(dirname(path));
    },
    finishOnboarding: (_ctx, input) => shell().finishOnboarding(input),
    passwordManagers: () => shell().vault.managers.status(),
    unlockBitwarden: async (_ctx, password) => { const state = await shell().vault.managers.unlockBitwarden(password); shell().log.add("info", "vault", "Unlocked Bitwarden for 30 minutes."); return state; },
    lockBitwarden: () => { shell().vault.managers.lockBitwarden(); },
    listOnePassword: (_ctx, vault, item) => shell().vault.managers.listOnePassword(vault ?? undefined, item ?? undefined),
    logins: () => shell().logins.list(),
    saveLogin: async (_ctx, draft) => { const info = await shell().logins.save(draft); shell().log.add("info", "vault", `Saved a login for ${info.host}.`); return info; },
    removeLogin: async (_ctx, id) => { await shell().logins.remove(id); shell().log.add("info", "vault", "Deleted a login."); },
    removeLoginTotp: (_ctx, id) => shell().logins.removeTotp(id),
    loginRequests: (_ctx, conversationId) => loginRequests.list(typeof conversationId === "string" ? conversationId : null),
    allLoginRequests: () => loginRequests.list(),
    answerLoginRequest: async (_ctx, id, draft) => { const info = await loginRequests.submit(id, draft); shell().log.add("info", "vault", `Saved a login for ${info.host} from a chat.`); return info; },
    declineLoginRequest: (_ctx, id) => { loginRequests.decline(id); },
  },
  instructions: (plan) => {
    // Called as a run starts: the shell learns who answers its conversation.
    instance?.planned(plan);
    const name = instance?.settings.userName;
    const lines = [name ? `The person you work for goes by ${name}.` : "", instance?.teammateNotes(plan) ?? ""].filter(Boolean);
    return lines.length ? lines.join("\n") : undefined;
  },
  tools: (plan, ctx) => [
    loginRequests.tool(),
    ...appTools(plan, ctx, shell),
    {
      name: "notifications_unread", readOnly: true, approval: "never",
      description: "List the person's unread notifications in Crew (replies in other chats, requests waiting on them, failures, spend caps), newest first, with their ids. Use it when they ask what they missed.",
      parameters: { type: "object", properties: {}, additionalProperties: false },
      run: () => {
        const unread = shell().notifier.feed().filter((entry) => !entry.read).slice(0, 50);
        if (!unread.length) return "No unread notifications.";
        return unread.map((entry) => `${entry.id} [${entry.kind}] ${new Date(entry.at).toISOString()} ${entry.title}${entry.body ? `: ${entry.body}` : ""}`).join("\n");
      },
    },
    {
      name: "notifications_mark_read", approval: "never",
      description: "Mark notifications as read after you told the person about them, by the ids notifications_unread gave. Only replies and news are marked; a request waiting on the person, a failure or a spend cap stays unread until they see it.",
      parameters: { type: "object", properties: { ids: { type: "array", items: { type: "string" } } }, required: ["ids"], additionalProperties: false },
      run: (args) => {
        const ids = Array.isArray(args.ids) ? args.ids.filter((id): id is string => typeof id === "string").slice(0, 200) : [];
        if (!ids.length) throw new Error("Give the ids from notifications_unread.");
        const marked = shell().notifier.markReadBy(ids);
        return marked === ids.length ? `Marked ${marked} as read.` : `Marked ${marked} as read; the others wait for the person or were already read.`;
      },
    },
    {
      name: "usage_read", readOnly: true, approval: "never",
      description: "Read how many credits you have used today, this month and in total, and the spend cap the person set for you, if any. Credits pay for model usage (1 credit = 1 cent). When a cap is reached you are paused until it resets or the person raises it.",
      parameters: { type: "object", properties: {}, additionalProperties: false },
      run: () => {
        const status = shell().status();
        const bot = status.bots[plan.speaker.id];
        const lines = [`Credits used by ${plan.speaker.name}: today ${credits(bot?.spend.today ?? 0)}, this month ${credits(bot?.spend.month ?? 0)}, in total ${credits(bot?.spend.total ?? 0)}.`];
        if (bot?.cap) lines.push(`Your cap: ${bot.cap.cap.credits} credits per ${bot.cap.cap.period === "total" ? "all time" : bot.cap.cap.period}; ${credits(bot.cap.spent)} used${bot.cap.reached ? " (reached)" : ""}${bot.cap.resetsAt ? `, resets ${new Date(bot.cap.resetsAt).toISOString()}` : ""}.`);
        else lines.push("You have no spend cap.");
        if (status.appCap) lines.push(`Every bot together: ${credits(status.appCap.spent)} of ${status.appCap.cap.credits} credits per ${status.appCap.cap.period === "total" ? "all time" : status.appCap.cap.period}.`);
        return lines.join("\n");
      },
    },
    {
      name: "secrets_list", readOnly: true, approval: "never",
      description: "List the secrets (API keys, tokens, passwords) the person stored for you in Crew's vault: their names and what each is for, never their values. Use secrets_run to run a command that needs them.",
      parameters: { type: "object", properties: {}, additionalProperties: false },
      run: async () => {
        const allowed = await shell().vault.allowed(plan.speaker.id);
        if (!allowed.length) return "No secrets are stored for you. Ask the person to add one in Settings, Secrets.";
        return allowed.map((entry) => `${entry.name}${entry.description ? `: ${entry.description}` : ""}`).join("\n");
      },
    },
    {
      name: "secrets_run",
      // A command holding secrets can send them anywhere: the person approves each run, seeing the command and the names.
      approval: "outbound",
      description: "Run one shell command in your working folder with some of your secrets set as environment variables of the same name (for example curl -H \"Authorization: Bearer $GITHUB_TOKEN\" ...). You never see the values: any value in the output is replaced by [NAME]. Do not print, save or send secret values elsewhere. Times out after 2 minutes.",
      parameters: { type: "object", properties: {
        command: { type: "string", description: "The shell command (sh -c)." },
        secrets: { type: "array", items: { type: "string" }, description: "Names from secrets_list to set in the command's environment." },
      }, required: ["command", "secrets"], additionalProperties: false },
      run: async (args, call) => {
        const command = args.command, names = args.secrets;
        if (typeof command !== "string" || !command.trim() || command.length > 20_000) throw new Error("Give the command to run.");
        if (!Array.isArray(names) || names.length > 20 || !names.every((name) => typeof name === "string")) throw new Error("List the names of the secrets the command needs.");
        const s = shell();
        const values = await s.vault.valuesFor(plan.speaker.id, names as string[]);
        s.log.add("info", "vault", `${plan.speaker.name} ran a command with ${values.length} secret(s).`);
        return runWithSecrets(command, await s.platform.workingDirectory(plan.conversationId), values, call.signal);
      },
    },
  ],
  // A capped bot's messages wait in the run scheduler's one queue (reason "cap"); pausing is the roster's.
  capped: (plan) => instance?.capped(plan) ?? false,
  onReady: async (ctx: CrewFeatureContext) => {
    if (!hasShellPlatform()) return;
    instance?.stop();
    instance = new CrewShell(ctx, shellPlatform());
    await instance.start();
  },
  onRunStart: (run) => instance?.runStarted(run.chat, run.conversationId, run.runId),
  onRunEnd: (run) => instance?.runEnded(run.chat, run.conversationId, run.runId, run.status),
  onRemoved: async (kind, record) => {
    if (!instance) return;
    if (kind === "bot") await instance.vault.forgetBot(record.id);
    instance.changed();
  },
});

/** For tests: forgets the running shell. */
export function resetShellForTests(): void {
  instance?.stop();
  instance = null;
}
