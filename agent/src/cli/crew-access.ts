/**
 * `exp-code crew` verbs for access and care: login, logout, whoami, token, doctor and config.
 */

import { readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { BOT_REFUSAL, clientName, type CrewKeyView, type CrewScope, forgetLogin, insideBot, loginsPath, pair, resolveKey, saveLogin, savedLogin, savedLoginInfo } from "./crew-auth.js";
import { CREW_EXIT, exitForError, parseCrewDuration, UsageError } from "./crew-args.js";
import { CrewControlClient, CrewControlError, type CrewHealth } from "./crew-client.js";
import { call, type Context, plural, printJson, table, type VerbAction, writeOut } from "./crew-context.js";
import { checkData, listBackups, restoreOffline } from "./crew-doctor.js";

const DAY = 86_400_000;
const MAX_KEY_MS = 180 * DAY;
const EXPIRY_WARNING_DAYS = 14;

function scopeOf(ctx: Context): CrewScope {
  const scope = ctx.parsed.values.get("--scope") ?? "control";
  if (scope !== "read" && scope !== "control") throw new UsageError("--scope is read or control.");
  return scope;
}

function notInBot(ctx: Context): void {
  if (insideBot(ctx.env) !== undefined) throw new CrewControlError("forbidden", `${BOT_REFUSAL} Run this in your own terminal.`);
}

const day = (at: number | null): string => (at === null ? "never" : new Date(at).toLocaleDateString("en-CA"));

/** Whether the app answers at all (no key needed). */
async function reachable(ctx: Context): Promise<boolean> {
  try {
    const client = await CrewControlClient.open(ctx.dataDir);
    try {
      await client.request("hello", {}, AbortSignal.any([ctx.signal, AbortSignal.timeout(5000)]));
      return true;
    } finally {
      client.close();
    }
  } catch (error) {
    if (error instanceof CrewControlError && ["not_running", "closed", "unavailable"].includes(error.code)) return false;
    throw error;
  }
}

async function doctorOnce(ctx: Context): Promise<{ code: number; report: unknown; lines: string[] }> {
  const lines: string[] = [];
  try {
    const health = (await call(ctx, "health")) as CrewHealth;
    const result = (await call(ctx, "doctor")) as { ready: boolean; checks: { name: string; ok: boolean; detail: string }[] };
    lines.push(`ok    app         Crew ${health.version} answers${health.headless ? " (no window)" : ""}.`);
    for (const check of result.checks) lines.push(`${check.ok ? "ok  " : "fail"}  ${check.name.padEnd(10)}  ${check.detail}`);
    return { code: result.ready ? CREW_EXIT.ok : CREW_EXIT.failed, report: { reachable: true, app: health, ...result }, lines };
  } catch (error) {
    if (!(error instanceof CrewControlError)) throw error;
    lines.push(`fail  app         ${error.message}`);
    return { code: exitForError(error.code), report: { reachable: !["not_running", "closed"].includes(error.code), ready: false, error: error.message }, lines };
  }
}

export const accessVerbs: Record<string, VerbAction> = {
  async login(ctx) {
    notInBot(ctx);
    const scope = scopeOf(ctx);
    // Metadata only: reading the earlier key would show a keychain prompt.
    const earlier = await savedLoginInfo(ctx.env, ctx.dataDir);
    if (!ctx.quiet && !ctx.json) ctx.io.stderr.write("exp-code crew: allow this computer in the Crew app window...\n");
    const minted = await pair(ctx.dataDir, { name: clientName(ctx.parsed.values.get("--name")), scope }, ctx.signal);
    const where = await saveLogin(ctx.env, ctx.dataDir, { id: minted.key.id, name: minted.key.name, scope: minted.key.scope, token: minted.token, savedAt: new Date().toISOString() });
    // The key this one replaces is ended in the app, best effort: by id with the new key when it
    // may, else with the earlier key itself when it is still in the file (a key only in the
    // keychain is left for Settings, Sharing, so login shows no second prompt).
    if (earlier !== undefined && earlier.id !== minted.key.id) {
      const revoke = minted.key.scope === "control"
        ? { token: minted.token, method: "tokens.revoke", params: { id: earlier.id } }
        : earlier.token !== undefined ? { token: earlier.token, method: "tokens.revokeSelf", params: {} } : undefined;
      if (revoke !== undefined) {
        await CrewControlClient.open(ctx.dataDir, revoke.token).then(async (client) => {
          try { await client.request(revoke.method, revoke.params); } finally { client.close(); }
        }).catch(() => undefined);
      }
    }
    const place = where === "keychain" ? "your login keychain (macOS asks before each use; click Allow, not Always Allow)" : loginsPath(ctx.env);
    if (ctx.json) printJson(ctx, { key: minted.key, saved: where === "keychain" ? "keychain" : loginsPath(ctx.env) });
    else if (!ctx.quiet) ctx.io.stdout.write(`Signed in to Crew as ${minted.key.name} (${minted.key.scope}). The key is saved in ${place}.\n`);
    return CREW_EXIT.ok;
  },

  async logout(ctx) {
    notInBot(ctx);
    const info = await savedLoginInfo(ctx.env, ctx.dataDir);
    if (info === undefined) {
      if (!ctx.quiet && !ctx.json) ctx.io.stdout.write("This computer has no Crew key for this profile.\n");
      if (ctx.json) printJson(ctx, { loggedOut: false });
      return CREW_EXIT.ok;
    }
    let revoked = false;
    // On macOS this reads the keychain; a denied prompt still forgets the key here.
    const saved = await savedLogin(ctx.env, ctx.dataDir, (line) => ctx.io.stderr.write(line)).catch((error: unknown) => {
      if (error instanceof CrewControlError) return undefined;
      throw error;
    });
    if (saved !== undefined) try {
      const client = await CrewControlClient.open(ctx.dataDir, saved.token);
      try {
        await client.request("tokens.revokeSelf", {}, ctx.signal);
        revoked = true;
      } finally {
        client.close();
      }
    } catch (error) {
      if (!(error instanceof CrewControlError)) throw error;
      revoked = error.code === "unauthorized";
    }
    await forgetLogin(ctx.env, ctx.dataDir);
    if (ctx.json) printJson(ctx, { loggedOut: true, revokedInApp: revoked });
    else if (!ctx.quiet) {
      ctx.io.stdout.write("Forgot this computer's Crew key.\n");
      if (!revoked) ctx.fail(`${saved === undefined ? "the keychain did not give the key" : "the app was not reachable"}, so the key (${info.id}) still exists in the app. Revoke it in Settings, Sharing, or with exp-code crew token revoke ${info.id}.`);
    }
    return CREW_EXIT.ok;
  },

  async whoami(ctx) {
    const source = await resolveKey(ctx.env, ctx.dataDir, ctx.parsed.values.get("--token-file") !== undefined ? resolve(ctx.cwd, ctx.parsed.values.get("--token-file")!) : undefined, ctx.signal)
      .then((key) => key.source)
      .catch((error: unknown) => (error instanceof CrewControlError && error.code === "unauthorized" ? undefined : Promise.reject(error)));
    const up = await reachable(ctx);
    if (source === undefined || !up) {
      const report = { dataDir: ctx.dataDir, app: up ? "running" : "not running", key: source === undefined ? null : source };
      if (ctx.json) printJson(ctx, report);
      else {
        ctx.io.stdout.write(`Crew profile ${ctx.dataDir}\n`);
        ctx.io.stdout.write(up ? "The app is running.\n" : "The app is not running.\n");
        ctx.io.stdout.write(source === undefined ? "No key: run exp-code crew login.\n" : `Key from ${source}.\n`);
      }
      return source === undefined ? CREW_EXIT.timeout : CREW_EXIT.unavailable;
    }
    const who = (await call(ctx, "whoami")) as { key: CrewKeyView & { daysLeft: number | null }; app: { version: string; headless: boolean } };
    if (ctx.json) printJson(ctx, { dataDir: ctx.dataDir, source, ...who });
    else {
      ctx.io.stdout.write(`Crew app ${who.app.version}${who.app.headless ? " (no window)" : ""} at ${ctx.dataDir}\n`);
      ctx.io.stdout.write(`Key ${who.key.name} (${who.key.id}), ${who.key.scope}, from ${source === "saved" ? "this computer's login" : source === "bot" ? "this bot's run" : source}.\n`);
      if (who.key.daysLeft !== null) ctx.io.stdout.write(`It ends in ${plural(who.key.daysLeft, "day")}.\n`);
      if (who.key.daysLeft !== null && who.key.daysLeft < EXPIRY_WARNING_DAYS && !ctx.quiet) ctx.fail("the key ends soon. Run exp-code crew login again for a new one.");
    }
    return CREW_EXIT.ok;
  },

  async "token create"(ctx) {
    notInBot(ctx);
    const out = ctx.parsed.values.get("--out");
    if (out === undefined) throw new UsageError("the key is written only to a file: add --out FILE.");
    const expires = ctx.parsed.values.get("--expires");
    const days = expires === undefined ? undefined : parseCrewDuration(expires, MAX_KEY_MS) / DAY;
    const path = resolve(ctx.cwd, out);
    const minted = (await call(ctx, "tokens.create", { name: ctx.parsed.args[0], scope: scopeOf(ctx), ...(days !== undefined ? { days } : {}) })) as { token: string; key: CrewKeyView };
    try {
      await writeOut(ctx, path, `${minted.token}\n`, 0o600);
    } catch (error) {
      // Without the file nobody holds the key: end it.
      await call(ctx, "tokens.revoke", { id: minted.key.id }).catch(() => undefined);
      throw error;
    }
    if (ctx.json) printJson(ctx, { key: minted.key, path });
    else if (!ctx.quiet) ctx.io.stdout.write(`Wrote key ${minted.key.name} (${minted.key.id}, ${minted.key.scope}, ends ${day(minted.key.expiresAt)}) to ${path}. Use it with --token-file ${out}.\n`);
    return CREW_EXIT.ok;
  },

  async "token list"(ctx) {
    const result = (await call(ctx, "tokens.list")) as { keys: CrewKeyView[]; botControl: { id: string; name: string }[] };
    if (ctx.json) printJson(ctx, result);
    else {
      const rows = result.keys.map((key) => [key.id, key.name, key.scope, key.origin, `ends ${day(key.expiresAt)}`, `used ${day(key.lastUsedAt)}`, key.current === true ? "this one" : ""]);
      ctx.io.stdout.write(rows.length > 0 ? `${table(rows).map((line) => line.slice(2)).join("\n")}\n` : "No keys.\n");
      if (result.botControl.length > 0 && !ctx.quiet) ctx.io.stdout.write(`Bots allowed to control Crew (asked once per run): ${result.botControl.map((bot) => bot.name).join(", ")}.\n`);
    }
    return CREW_EXIT.ok;
  },

  async "token revoke"(ctx) {
    notInBot(ctx);
    const result = (await call(ctx, "tokens.revoke", { id: ctx.parsed.args[0] })) as { revoked: CrewKeyView };
    if (ctx.json) printJson(ctx, result);
    else if (!ctx.quiet) ctx.io.stdout.write(`Revoked ${result.revoked.name} (${result.revoked.id}).\n`);
    return CREW_EXIT.ok;
  },

  async health(ctx) {
    // Written by the app's health scan (desktop main/crew-features/health.ts): ids, counts and how runs ended.
    const saved = await readFile(join(ctx.dataDir, "crew", "health", "issues.json"), "utf8").then((text) => JSON.parse(text) as unknown, () => []);
    const issues = Array.isArray(saved) ? saved.filter((issue): issue is { kind: string; at: number; tool?: string; count?: number; status?: string; credits?: number; chat: { kind: string; id: string } } =>
      !!issue && typeof issue === "object" && typeof (issue as { kind?: unknown }).kind === "string" && typeof (issue as { at?: unknown }).at === "number") : [];
    if (ctx.json) printJson(ctx, { dataDir: ctx.dataDir, issues });
    else if (!issues.length) ctx.io.stdout.write("No issues in the last scans.\n");
    else for (const issue of issues) ctx.io.stdout.write(`${new Date(issue.at).toISOString()}  ${issue.kind.padEnd(14)}  ${issue.chat.kind} ${issue.chat.id}${issue.tool ? `  ${issue.tool} x${issue.count ?? 1}` : ""}${issue.status ? `  ${issue.status}` : ""}${issue.credits !== undefined ? `  ${issue.credits} credits` : ""}\n`);
    return CREW_EXIT.ok;
  },

  async doctor(ctx) {
    const data = ctx.parsed.bools.has("--data");
    if (ctx.parsed.bools.has("--fix") && !data) throw new UsageError("--fix repairs files: use it with --data.");
    if (data && ctx.parsed.values.has("--wait")) throw new UsageError("--wait checks the app; --data checks files. Use one.");
    if (data) {
      const checks = await checkData(ctx.dataDir, ctx.parsed.bools.has("--fix")).catch((error: Error) => {
        throw new CrewControlError("busy", error.message);
      });
      const problems = checks.filter((check) => !check.ok);
      if (ctx.json) printJson(ctx, { dataDir: ctx.dataDir, ok: problems.length === 0, checks });
      else for (const check of checks) ctx.io.stdout.write(`${check.ok ? (check.warning === true ? "note" : "ok  ") : "fail"}  ${check.name.padEnd(10)}  ${check.detail}\n`);
      if (problems.some((check) => check.fixable === true) && !ctx.parsed.bools.has("--fix") && !ctx.json) ctx.fail("run exp-code crew doctor --data --fix to repair what can be repaired.");
      return problems.length === 0 ? CREW_EXIT.ok : CREW_EXIT.dataProblem;
    }
    const waitText = ctx.parsed.values.get("--wait");
    const until = waitText === undefined ? 0 : Date.now() + parseCrewDuration(waitText);
    let result = await doctorOnce(ctx);
    while (result.code !== CREW_EXIT.ok && Date.now() < until && !ctx.signal.aborted) {
      await sleep(1000, undefined, { signal: ctx.signal }).catch(() => undefined);
      result = await doctorOnce(ctx);
    }
    if (ctx.json) printJson(ctx, { ...(result.report as object), exitCode: result.code });
    else ctx.io.stdout.write(`${result.lines.join("\n")}\n`);
    return result.code;
  },

  async "config backups"(ctx) {
    type Listed = { name: string; at: number; bytes: number; bots?: number; channels?: number };
    const backups: Listed[] = (await reachable(ctx))
      ? ((await call(ctx, "config.backups")) as { backups: { name: string; at: number; bytes: number; bots?: number; channels?: number }[] }).backups
      : await listBackups(ctx.dataDir);
    if (ctx.json) printJson(ctx, { backups });
    else if (backups.length === 0) ctx.io.stdout.write("No roster backups yet.\n");
    else {
      const rows = backups.map((backup) => [backup.name, new Date(backup.at).toLocaleString("en-CA", { hour12: false }), ...(backup.bots !== undefined ? [`${plural(backup.bots, "bot")}, ${plural(backup.channels ?? 0, "channel")}`] : [])]);
      ctx.io.stdout.write(`${(ctx.quiet ? backups.map((backup) => backup.name) : table(rows).map((line) => line.slice(2))).join("\n")}\n`);
    }
    return CREW_EXIT.ok;
  },

  async "config restore"(ctx) {
    notInBot(ctx);
    const dryRun = ctx.parsed.bools.has("--dry-run");
    const name = ctx.parsed.args[0]!;
    let result: { name: string; bots: number; channels: number; kept?: string };
    if (await reachable(ctx)) result = (await call(ctx, "config.restore", { name, ...(dryRun ? { dryRun } : {}) })) as typeof result;
    else {
      result = await restoreOffline(ctx.dataDir, name, dryRun).catch((error: Error) => {
        throw new CrewControlError(/no backup|no roster backups/i.test(error.message) ? "not_found" : "invalid", error.message);
      });
    }
    if (ctx.json) printJson(ctx, { ...result, dryRun });
    else if (!ctx.quiet) {
      ctx.io.stdout.write(`${dryRun ? "Would restore" : "Restored"} ${result.name}: ${plural(result.bots, "bot")}, ${plural(result.channels, "channel")}.\n`);
      if (result.kept !== undefined) ctx.io.stdout.write(`The roster it replaced is kept as ${result.kept}.\n`);
    }
    return CREW_EXIT.ok;
  }
};
