import { runningShell } from "./shell/index.js";
import type { CapStatus } from "./shell/ledger.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * The spending check before the board starts a card on its own. Automatic starts are unattended
 * work, so they stop at the app's spend limit (Settings > Spending, P9's ledger) and when the
 * account has no credits left; one refusal pauses every automatic start until the limit resets
 * or credits come back. Starts the person makes by hand are not checked here: the shell holds
 * messages of capped bots itself.
 */

/** Why automatic starts wait: the app's spend limit (until it resets) or an empty credit balance. */
export interface DispatchPause { reason: "app-cap" | "credits"; since: number; until: number | null }

/** What the check reads; injected so tests need no shell or gateway. */
export interface CapsFacts { appCap: CapStatus | null; balanceCredits: number | null }
export type CapsReader = () => Promise<CapsFacts>;

/** How long a credit balance read is trusted before the gateway is asked again. */
export const BALANCE_TTL_MS = 60_000;

/** The pause the facts call for, or null when starts may go. Pure. */
export function pauseFor(facts: CapsFacts, now: number, previous: DispatchPause | null): DispatchPause | null {
  if (facts.appCap?.reached) return { reason: "app-cap", since: previous?.reason === "app-cap" ? previous.since : now, until: facts.appCap.resetsAt };
  if (facts.balanceCredits !== null && facts.balanceCredits <= 0) return { reason: "credits", since: previous?.reason === "credits" ? previous.since : now, until: null };
  return null;
}

/** The default reader: the shell's app cap and the account's balance through the app's gateway read. */
export function shellCapsReader(ctx: CrewFeatureContext, now: () => number = Date.now): CapsReader {
  let balance: { value: number | null; at: number } | null = null;
  return async () => {
    const shell = runningShell();
    const cap = shell?.settings.appCap ?? null;
    const appCap = shell && cap ? shell.ledger.capStatus(null, cap, now()) : null;
    if (!balance || now() - balance.at >= BALANCE_TTL_MS) {
      // A failed read never pauses work: only a balance the gateway reports as empty does.
      const value = await (ctx.app.accountUsage?.() ?? Promise.resolve(null)).then((usage) => usage?.balanceCredits ?? null, () => null);
      balance = { value, at: now() };
    }
    return { appCap, balanceCredits: balance.value };
  };
}
