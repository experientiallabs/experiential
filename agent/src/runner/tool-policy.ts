/**
 * Which tools a run may list and call, and how many calls one run may make. A host sends it in
 * the run spec (`RunSpec.toolPolicy`); the runner applies it to every tool it would declare to
 * the model, its own and the host's, and a desktop host applies the same policy to its host
 * tools before the runner sees them.
 *
 * Entries are exact tool names or a prefix ending in one `*` (`github_*`). A policy only ever
 * removes tools: it never adds one, and it never bypasses a tool's own approval.
 */

export interface ToolPolicy {
  /** When present, only matching tools are listed; an empty list lists none. */
  allow?: string[];
  /** Matching tools are never listed. Wins over `allow`. */
  deny?: string[];
  /**
   * Narrower rules for the tools under one prefix (a connector's tools): only the named ones
   * (`allow`), and only those that just read (`readOnly`, judged by the tool's read-only flag).
   * Every scope whose prefix matches a tool must pass.
   */
  scopes?: ToolScope[];
  /** Tool calls one run may make (its own and its subagents'); the next call ends the run with status `limit`. */
  maxToolCalls?: number;
}

export interface ToolScope {
  prefix: string;
  allow?: string[];
  readOnly?: boolean;
}

/** A tool as a policy judges it: its name and, for host tools, whether it only reads. */
export interface PolicyTool {
  name: string;
  readOnly?: boolean;
}

const ENTRY = /^[A-Za-z0-9_.-]{1,128}\*?$/;
export const MAX_POLICY_ENTRIES = 2_048;
export const MAX_TOOL_CALLS_LIMIT = 10_000;

/** The policy after checking its shape, or an error a host can show. */
export function checkedToolPolicy(value: unknown): ToolPolicy {
  if (value === null || typeof value !== "object" || Array.isArray(value)) throw new Error("The tool policy must be an object.");
  const raw = value as Record<string, unknown>;
  const entries = (list: unknown, field: string): string[] => {
    if (!Array.isArray(list) || list.length > MAX_POLICY_ENTRIES || !list.every((entry) => typeof entry === "string" && ENTRY.test(entry))) {
      throw new Error(`The tool policy's ${field} must be a list of tool names or prefixes ending in "*".`);
    }
    return [...new Set(list as string[])];
  };
  const policy: ToolPolicy = {};
  if (raw.allow !== undefined) policy.allow = entries(raw.allow, "allow");
  if (raw.deny !== undefined) policy.deny = entries(raw.deny, "deny");
  if (raw.scopes !== undefined) {
    if (!Array.isArray(raw.scopes) || raw.scopes.length > MAX_POLICY_ENTRIES) throw new Error("The tool policy's scopes must be a list.");
    policy.scopes = raw.scopes.map((scope: unknown) => {
      const { prefix, allow, readOnly } = (scope ?? {}) as Record<string, unknown>;
      if (typeof prefix !== "string" || !/^[A-Za-z0-9_.-]{1,128}$/.test(prefix)) throw new Error("A tool policy scope needs a tool name prefix.");
      if (readOnly !== undefined && typeof readOnly !== "boolean") throw new Error("A tool policy scope's readOnly must be true or false.");
      return { prefix, ...(allow === undefined ? {} : { allow: entries(allow, "scope allow") }), ...(readOnly === undefined ? {} : { readOnly }) };
    });
  }
  if (raw.maxToolCalls !== undefined) {
    const max = raw.maxToolCalls;
    if (typeof max !== "number" || !Number.isInteger(max) || max < 1 || max > MAX_TOOL_CALLS_LIMIT) throw new Error(`The tool policy's maxToolCalls must be a whole number from 1 to ${MAX_TOOL_CALLS_LIMIT}.`);
    policy.maxToolCalls = max;
  }
  return policy;
}

/** Whether one entry (a name or a `prefix*`) matches a tool name. */
function entryMatches(entry: string, name: string): boolean {
  return entry.endsWith("*") ? name.startsWith(entry.slice(0, -1)) : entry === name;
}

export function matchesAny(entries: readonly string[], name: string): boolean {
  return entries.some((entry) => entryMatches(entry, name));
}

/** Whether a policy lets this tool be listed and called. Without a policy every tool passes. */
export function permitsTool(policy: ToolPolicy | null | undefined, tool: PolicyTool): boolean {
  if (!policy) return true;
  if (policy.deny && matchesAny(policy.deny, tool.name)) return false;
  if (policy.allow && !matchesAny(policy.allow, tool.name)) return false;
  for (const scope of policy.scopes ?? []) {
    if (!tool.name.startsWith(scope.prefix)) continue;
    if (scope.allow && !matchesAny(scope.allow, tool.name)) return false;
    if (scope.readOnly && tool.readOnly !== true) return false;
  }
  return true;
}

/** The entries both lists match: a name kept when the other list matches it, the narrower of two overlapping prefixes. */
export function intersectEntries(left: readonly string[], right: readonly string[]): string[] {
  const result = new Set<string>();
  const add = (from: readonly string[], other: readonly string[]) => {
    for (const entry of from) {
      if (!entry.endsWith("*")) {
        if (matchesAny(other, entry)) result.add(entry);
        continue;
      }
      const prefix = entry.slice(0, -1);
      // A prefix survives whole when one of the other list's prefixes covers it.
      if (other.some((item) => item.endsWith("*") && prefix.startsWith(item.slice(0, -1)))) result.add(entry);
    }
  };
  add(left, right);
  add(right, left);
  return [...result];
}

/**
 * One policy from several: allow lists intersect, deny lists and scopes add up, and the lowest
 * call limit wins. Undefined when none of them says anything.
 */
export function mergeToolPolicies(policies: readonly (ToolPolicy | null | undefined)[]): ToolPolicy | undefined {
  let merged: ToolPolicy | undefined;
  for (const policy of policies) {
    if (!policy) continue;
    const next: ToolPolicy = { ...merged };
    if (policy.allow) next.allow = next.allow ? intersectEntries(next.allow, policy.allow) : [...policy.allow];
    if (policy.deny) next.deny = [...new Set([...(next.deny ?? []), ...policy.deny])];
    if (policy.scopes?.length) next.scopes = [...(next.scopes ?? []), ...policy.scopes];
    if (policy.maxToolCalls !== undefined) next.maxToolCalls = Math.min(next.maxToolCalls ?? Number.POSITIVE_INFINITY, policy.maxToolCalls);
    merged = next;
  }
  return merged;
}

/** What the run tells its host after the tool calls of one run passed the limit. */
export function toolCallLimitMessage(limit: number): string {
  return `Stopped after ${limit} tool ${limit === 1 ? "call" : "calls"}, the most one message may make. Send another message to continue.`;
}
