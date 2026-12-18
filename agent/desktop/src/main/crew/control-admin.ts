import { join } from "node:path";
import { writeJson } from "../storage.js";
import { checkedRoster } from "./backups.js";
import { ControlError, CONTROL_PROTOCOL, type ControlCaller } from "./control.js";
import { pausedChats } from "./control-holds.js";
import { flag, type ControlDeps, type ControlMethods } from "./control-target.js";
import { checkedClient, checkedName, checkedScope, DEFAULT_TOKEN_DAYS, MAX_TOKEN_DAYS, PairingThrottle } from "./pairing.js";
import { summarizeTurn } from "./transcript.js";

const DAY = 24 * 60 * 60 * 1000;

/** Keys a bot holds may only work with Crew's bots and channels, never with keys or backups. */
function notBot(caller: ControlCaller, what: string): void {
  if (caller.token?.origin === "bot") throw new ControlError("forbidden", `A bot cannot ${what}.`);
}

/**
 * Who may connect, and the app's own care: hello and pairing (no key), whoami, keys, health checks,
 * roster backups and quitting a headless host.
 */
export function adminMethods(deps: ControlDeps): ControlMethods {
  const { ctx, tokens } = deps;
  const app = ctx.app;
  const throttle = new PairingThrottle();
  /** Each bot run is asked about once: its answer stands until the run ends. */
  const runAnswers = new Map<string, Promise<boolean>>();
  app.listen({ ended: (run) => { runAnswers.delete(run.runId); tokens.endRun(run.runId); } });

  async function pairBot(params: Record<string, unknown>, signal: AbortSignal) {
    const client = checkedClient(params);
    const bot = params.bot as { id?: unknown; runId?: unknown };
    if (typeof bot?.id !== "string" || typeof bot.runId !== "string") throw new ControlError("invalid", "A bot's request names its bot id and run id.");
    // A bot's own run says its bot id; a channel run says `channel:<id>` and speaks for the bot answering in it.
    const run = app.activeRuns().find((entry) => entry.runId === bot.runId);
    const chat = run ? ctx.chatFor(run.conversationId) : null;
    const speakerId = chat?.kind === "bot" && chat.id === bot.id ? chat.id
      : chat?.kind === "channel" && bot.id === `channel:${chat.id}` ? app.roster.speakers(chat.id)[bot.runId] : undefined;
    const record = speakerId ? ctx.roster().bots.find((entry) => entry.id === speakerId) : undefined;
    if (!record || !run) throw new ControlError("forbidden", "Only a bot's own running turn may ask to control Crew.");
    if (!tokens.botControl().includes(record.id)) {
      throw new ControlError("forbidden", `${record.name} may not control Crew. The user allows it with exp-code crew bots allow-control ${record.name} in their own terminal.`);
    }
    if (deps.headless) throw new ControlError("forbidden", "Crew is running without a window, so nobody can approve a bot's request.");
    const runId = bot.runId;
    let answer = runAnswers.get(runId);
    if (!answer) {
      answer = throttle.run(() => deps.askPairing(client, { name: record.name }, signal));
      runAnswers.set(runId, answer);
      answer.catch(() => runAnswers.delete(runId));
    }
    if (!await answer) throw new ControlError("forbidden", `The user did not let ${record.name} control Crew during this run.`);
    const minted = await tokens.mint({ name: `${record.name} (this run)`, scope: client.scope, origin: "bot", botId: record.id, runId });
    return { token: minted.token, key: minted.record };
  }

  return {
    hello: { access: "public", async run() {
      return { protocol: CONTROL_PROTOCOL, version: app.version, headless: deps.headless, pairing: !deps.headless };
    } },
    pair: { access: "public", async run(params, signal) {
      if (params.bot !== undefined) return pairBot(params, signal);
      const client = checkedClient(params);
      if (deps.headless) throw new ControlError("forbidden", "Crew is running without a window (exp-code crew serve), so nobody can approve a new program. Use the key serve saved, or open the app.");
      const allowed = await throttle.run(() => deps.askPairing(client, undefined, signal));
      if (!allowed) throw new ControlError("forbidden", "The request was denied in the Crew app.");
      const minted = await tokens.mint({ name: client.name, scope: client.scope, origin: "paired" });
      return { token: minted.token, key: minted.record };
    } },
    whoami: { access: "read", async run(_params, _signal, caller) {
      const key = caller.token!;
      const left = key.expiresAt === null ? null : Math.max(0, Math.floor((key.expiresAt - Date.now()) / DAY));
      return { key: { id: key.id, name: key.name, scope: key.scope, origin: key.origin, expiresAt: key.expiresAt, daysLeft: left }, app: { version: app.version, headless: deps.headless, protocol: CONTROL_PROTOCOL } };
    } },
    "tokens.list": { access: "control", async run(_params, _signal, caller) {
      notBot(caller, "list keys");
      return { keys: tokens.list().map((key) => ({ ...key, current: key.id === caller.token!.id })), botControl: tokens.botControl().map((id) => ({ id, name: ctx.roster().bots.find((bot) => bot.id === id)?.name ?? "(removed bot)" })) };
    } },
    "tokens.create": { access: "control", async run(params, _signal, caller) {
      notBot(caller, "make keys");
      const days = params.days === undefined ? DEFAULT_TOKEN_DAYS : params.days;
      if (typeof days !== "number" || days <= 0 || days > MAX_TOKEN_DAYS) throw new ControlError("invalid", `A key lasts 1 to ${MAX_TOKEN_DAYS} days.`);
      const minted = await tokens.mint({ name: checkedName(params.name), scope: checkedScope(params.scope), origin: "created", days });
      return { token: minted.token, key: minted.record };
    } },
    "tokens.revoke": { access: "control", async run(params, _signal, caller) {
      notBot(caller, "revoke keys");
      return { revoked: await tokens.revoke(params.id) };
    } },
    /** Any key may end itself (logout). */
    "tokens.revokeSelf": { access: "read", async run(_params, _signal, caller) {
      return { revoked: await tokens.revoke(caller.token!.id) };
    } },
    doctor: { access: "read", async run() {
      const checks: { name: string; ok: boolean; detail: string }[] = [];
      const models = await app.models().catch(() => []);
      checks.push({ name: "signed in", ok: models.length > 0, detail: models.length ? "The app is signed in to the gateway." : "The app is signed out. Sign in in the Crew app." });
      checks.push({ name: "models", ok: models.length > 0, detail: `${models.length} model${models.length === 1 ? "" : "s"} available.` });
      const roster = ctx.roster();
      const ids = new Set(roster.bots.map((bot) => bot.id));
      const missing: string[] = [];
      for (const record of [...roster.bots, ...roster.channels]) {
        try { app.conversation(record.conversationId); } catch { missing.push(record.name); }
      }
      const dangling = roster.channels.filter((channel) => !ids.has(channel.leadId) || channel.memberIds.some((id) => !ids.has(id))).map((channel) => channel.name);
      checks.push({ name: "roster", ok: !missing.length && !dangling.length,
        detail: missing.length ? `Conversations are missing for ${missing.join(", ")}.` : dangling.length ? `Channels name removed bots: ${dangling.join(", ")}.` : `${roster.bots.length} bots and ${roster.channels.length} channels, all consistent.` });
      const active = new Set(app.activeRuns().map((run) => run.runId));
      let orphaned = 0;
      for (const record of [...roster.bots, ...roster.channels]) {
        const turns = await app.history(record.conversationId).catch(() => []);
        orphaned += turns.map(summarizeTurn).filter((turn) => turn.status === "running" && !active.has(turn.runId)).length;
      }
      checks.push({ name: "runs", ok: orphaned === 0, detail: orphaned ? `${orphaned} run${orphaned === 1 ? "" : "s"} ended without a record (the app was closed mid-run). They show as interrupted; nothing to repair.` : "No unfinished runs." });
      const paused = pausedChats(roster);
      checks.push({ name: "paused", ok: true, detail: paused.length ? `Paused: ${paused.map((entry) => entry.name).join(", ")}.` : "Nothing is paused." });
      return { ready: checks.every((check) => check.ok || check.name === "runs"), checks };
    } },
    "events.next": { access: "read", async run(params, signal) {
      return deps.events.next(params, signal);
    } },
    "config.backups": { access: "read", async run() {
      return { backups: await deps.backups.list() };
    } },
    "config.restore": { access: "control", async run(params, _signal, caller) {
      notBot(caller, "restore the roster");
      const backup = await deps.backups.read(params.name);
      const roster = checkedRoster(backup.text);
      const missing = [...roster.bots, ...roster.channels].filter((record) => { try { app.conversation(record.conversationId); return false; } catch { return true; } });
      if (missing.length) throw new ControlError("invalid", `This backup names ${missing.length} bot or channel conversation${missing.length === 1 ? "" : "s"} that no longer exist, so restoring it would leave broken records. Choose a newer backup.`);
      if (app.activeRuns().length) throw new ControlError("busy", "Bots are working. Restore the roster when nothing runs.");
      const plan = { name: backup.name, bots: roster.bots.length, channels: roster.channels.length, current: { bots: ctx.roster().bots.length, channels: ctx.roster().channels.length } };
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, ...plan };
      if (!app.reloadRoster) throw new ControlError("unavailable", "This Crew app cannot reload its roster.");
      // The roster being replaced is kept as a backup first.
      const kept = await deps.backups.backup();
      await writeJson(join(deps.backups.directory, "..", "roster.json"), JSON.parse(backup.text));
      await app.reloadRoster();
      return { ...plan, restored: true, ...(kept ? { kept } : {}) };
    } },
    "host.quit": { access: "control", async run(_params, _signal, caller) {
      notBot(caller, "stop the Crew host");
      if (!deps.quit) throw new ControlError("invalid", "Only a headless host (exp-code crew serve) quits this way. Quit the app from its window.");
      setTimeout(() => deps.quit!(), 50);
      return { quitting: true };
    } },
  };
}
