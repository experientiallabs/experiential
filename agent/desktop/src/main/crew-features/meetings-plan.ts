/**
 * The room plan: one shared Markdown page per channel, every save a new version. Old versions are
 * kept (the newest `PLAN_VERSIONS_KEPT`) so any of them can be restored as a new version.
 */

export interface PlanVersion { version: number; text: string; savedAt: string; by: string; restoredFrom?: number }
export interface PlanDocument { channelId: string; versions: PlanVersion[] }

export const PLAN_VERSIONS_KEPT = 50;
export const PLAN_MAX_CHARS = 60_000;

/** `plan-<channel id>.json`, a name the feature context accepts. */
export function planFile(channelId: string): string {
  if (!/^[a-z0-9][a-z0-9-]{0,56}$/.test(channelId)) throw new Error("Unknown channel.");
  return `plan-${channelId}.json`;
}

export function emptyPlan(channelId: string): PlanDocument {
  return { channelId, versions: [] };
}

export function currentVersion(plan: PlanDocument): PlanVersion | null {
  return plan.versions.at(-1) ?? null;
}

function checkText(text: unknown): string {
  if (typeof text !== "string") throw new Error("Write the plan as Markdown text.");
  if (text.length > PLAN_MAX_CHARS) throw new Error(`The plan is limited to ${PLAN_MAX_CHARS.toLocaleString("en-US")} characters.`);
  return text.replace(/\r\n?/g, "\n");
}

function append(plan: PlanDocument, next: Omit<PlanVersion, "version">): PlanDocument {
  const version = (currentVersion(plan)?.version ?? 0) + 1;
  return { ...plan, versions: [...plan.versions, { version, ...next }].slice(-PLAN_VERSIONS_KEPT) };
}

/**
 * Saves a new version. With `expected`, refuses when someone saved in between, so two bots
 * editing at once do not overwrite each other.
 */
export function writePlan(plan: PlanDocument, text: unknown, by: string, expected?: unknown, at = new Date()): PlanDocument {
  const body = checkText(text);
  const now = currentVersion(plan)?.version ?? 0;
  if (expected !== undefined && expected !== null && expected !== now) {
    throw new Error(`The plan changed since version ${String(expected)} (it is at version ${now} now). Read it again, then write.`);
  }
  if (currentVersion(plan)?.text === body) return plan;
  return append(plan, { text: body, savedAt: at.toISOString(), by });
}

/** Restores an old version as a new one. */
export function restorePlan(plan: PlanDocument, version: unknown, by: string, at = new Date()): PlanDocument {
  const old = plan.versions.find((entry) => entry.version === version);
  if (!old) throw new Error(`Version ${String(version)} is not in the plan's history.`);
  if (old === currentVersion(plan)) return plan;
  return append(plan, { text: old.text, savedAt: at.toISOString(), by, restoredFrom: old.version });
}

/** The history as the tool's text answer, newest first. */
export function describeHistory(plan: PlanDocument): string {
  if (!plan.versions.length) return "The plan has no versions yet.";
  return [...plan.versions].reverse().map((entry) => `v${entry.version} by ${entry.by} at ${entry.savedAt}${entry.restoredFrom ? ` (restored v${entry.restoredFrom})` : ""}: ${entry.text.split("\n").find((line) => line.trim())?.slice(0, 80) ?? "(empty)"}`).join("\n");
}
