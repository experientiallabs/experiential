import { useEffect, useSyncExternalStore } from "react";
import type { AccountUsage, DailyModelAllowance } from "../../../../shared.js";

/** The account's balance and daily allowances, read once for every surface that shows them. */
let usage: AccountUsage | null = null;
let readAt = 0;
let pending: Promise<AccountUsage | null> | null = null;
const listeners = new Set<() => void>();
const REFRESH_MS = 60_000;

/** Reads the account's usage again (at most every 30 s unless `force`). */
export function refreshUsage(force = false): Promise<AccountUsage | null> {
  if (pending) return pending;
  if (!force && Date.now() - readAt < REFRESH_MS / 2) return Promise.resolve(usage);
  readAt = Date.now();
  pending = window.desktop.accountUsage().then((next) => next, () => null).then((next) => {
    pending = null;
    if (next) usage = next;
    for (const listener of listeners) listener();
    return usage;
  });
  return pending;
}

/** The account's usage, read on mount and every minute while something shows it. */
export function useAccountUsage(): AccountUsage | null {
  const value = useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => usage);
  useEffect(() => {
    void refreshUsage();
    const timer = window.setInterval(() => void refreshUsage(), REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  return value;
}

/**
 * The daily allowance that governs a model: the one named for it (or for the model an alias resolves to),
 * else the plan's shared one, else the fullest. Null when the plan reports none.
 */
export function allowanceFor(daily: readonly DailyModelAllowance[] | null | undefined, models: readonly string[]): DailyModelAllowance | null {
  if (!daily?.length) return null;
  return daily.find((entry) => entry.model && models.includes(entry.model.slug))
    ?? daily.find((entry) => !entry.model)
    ?? [...daily].sort((a, b) => b.percent - a.percent)[0]!;
}

/** Where an allowance stands: amber from 80%, red at 100%. */
export function usageState(percent: number): "ok" | "near" | "reached" {
  return percent >= 100 ? "reached" : percent >= 80 ? "near" : "ok";
}
