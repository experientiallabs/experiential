/**
 * Which gateway model a subagent runs on.
 *
 * A task names its model the way a person would: the gateway's slug (`gemini-4-neon`), the slug
 * with the provider prefix `/model` shows (`experiential/gemini-4-neon`), a vendor-style spelling
 * (`google/gemini-4-neon`), a display-name spelling (`Gemini 4 Neon`), or a short name that
 * picks out one model (`neon`). A name that matches several models, or none, is refused with the
 * close matches, so a subagent never runs on a model nobody chose.
 *
 * The default model of a task that names none comes, in order, from the agent definition it runs
 * (`model:` in its frontmatter), the saved setting (`/subagent-model`), the environment
 * (`EXP_CODE_SUBAGENT_MODEL`), and else the parent session's own model.
 */

import { GATEWAY_PROVIDER_ID } from "../gateway/config.js";

/** The environment variable that sets the default subagent model. */
export const SUBAGENT_MODEL_ENV = "EXP_CODE_SUBAGENT_MODEL";

/** How a model name resolved: one listed id, or why not (with the candidates worth showing). */
export type ModelResolution =
  | { status: "resolved"; id: string }
  | { status: "ambiguous"; query: string; candidates: string[] }
  | { status: "unknown"; query: string; candidates: string[] };

/** How many close matches an error names. */
const MAX_SUGGESTIONS = 8;

/** The words of a model name: `Gemini 4 Neon`, `gemini-4-neon` and `gemini_4_neon` agree. */
function words(name: string): string[] {
  return name
    .toLowerCase()
    .split(/[\s\-_/:]+/)
    .filter((word) => word !== "");
}

/** A name as a slug: lowercase, words joined with `-`. */
function slugOf(name: string): string {
  return words(name).join("-");
}

/** Edit distance, for "did you mean" suggestions. */
function distance(a: string, b: string): number {
  let previous = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const current = [i];
    for (let j = 1; j <= b.length; j++) current.push(Math.min(previous[j]! + 1, current[j - 1]! + 1, previous[j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1)));
    previous = current;
  }
  return previous[b.length]!;
}

/** The listed ids closest to a name that matched nothing. */
function closeMatches(query: string, listed: readonly string[]): string[] {
  const slug = slugOf(query);
  const queryWords = new Set(words(query));
  const scored = listed.map((id) => {
    const idWords = words(id);
    const shared = idWords.filter((word) => queryWords.has(word) || [...queryWords].some((q) => q.length >= 3 && word.startsWith(q))).length;
    return { id, shared, distance: Math.min(distance(slug, slugOf(id)), ...idWords.map((word) => distance(slug, word))) };
  });
  const limit = Math.max(2, Math.floor(slug.length / 3));
  return scored
    .filter((entry) => entry.shared > 0 || entry.distance <= limit)
    .sort((a, b) => b.shared - a.shared || a.distance - b.distance || a.id.localeCompare(b.id))
    .slice(0, MAX_SUGGESTIONS)
    .map((entry) => entry.id);
}

/** The one candidate, or an ambiguity naming them all (sorted). */
function oneOf(query: string, matches: string[]): ModelResolution | undefined {
  const unique = [...new Set(matches)];
  if (unique.length === 1) return { status: "resolved", id: unique[0]! };
  if (unique.length > 1) return { status: "ambiguous", query, candidates: unique.sort() };
  return undefined;
}

/**
 * Resolve a model name against the gateway's listed ids (see the module comment). Tried in order,
 * the first step with any match decides: the exact id (case-insensitive, with or without the
 * `experiential/` prefix); the id after any other `vendor/` prefix; the name as a slug (display
 * names); every word of the name being a word of the id (`neon`, `4 neon`); the slug as part of
 * an id.
 */
export function resolveModelName(name: string, listed: readonly string[]): ModelResolution {
  const query = name.trim();
  const lower = query.toLowerCase();
  const bare = lower.startsWith(`${GATEWAY_PROVIDER_ID}/`) ? lower.slice(GATEWAY_PROVIDER_ID.length + 1) : lower;
  if (bare === "") return { status: "unknown", query, candidates: [] };
  const byLower = (wanted: string) => listed.filter((id) => id.toLowerCase() === wanted);
  const exact = oneOf(query, byLower(bare));
  if (exact) return exact;
  const slash = bare.indexOf("/");
  if (slash > 0) {
    const vendorless = oneOf(query, byLower(bare.slice(slash + 1)));
    if (vendorless) return vendorless;
  }
  const slug = slugOf(bare);
  const bySlug = oneOf(query, listed.filter((id) => slugOf(id) === slug));
  if (bySlug) return bySlug;
  const queryWords = words(slash > 0 ? bare.slice(slash + 1) : bare);
  const byWords = oneOf(
    query,
    listed.filter((id) => {
      const idWords = words(id);
      return queryWords.every((word) => idWords.includes(word));
    })
  );
  if (byWords) return byWords;
  const byPart = oneOf(query, listed.filter((id) => slugOf(id).includes(slug)));
  if (byPart) return byPart;
  return { status: "unknown", query, candidates: closeMatches(bare, listed) };
}

/** What a failed resolution tells the model (or the user): the name and the close matches. */
export function resolutionProblem(resolution: Exclude<ModelResolution, { status: "resolved" }>): string {
  const shown = resolution.candidates.slice(0, MAX_SUGGESTIONS);
  const more = resolution.candidates.length > shown.length ? `, and ${resolution.candidates.length - shown.length} more` : "";
  if (resolution.status === "ambiguous") {
    return `Model "${resolution.query}" matches several models: ${shown.join(", ")}${more}. Name one of them exactly.`;
  }
  const close = shown.length > 0 ? ` Close matches: ${shown.join(", ")}.` : "";
  return `The gateway lists no model "${resolution.query}".${close} Run exp-code --list-models to see every model.`;
}

/** Where a task's model came from (shown with each subagent's result). */
export type ModelSource = "task" | "agent" | "setting" | "env" | "parent";

/** The inputs of the default-model precedence, each undefined when it names nothing. */
export interface ModelChoices {
  task?: string;
  agent?: string;
  setting?: string;
  env?: string;
  parent?: string;
}

/** Pick the model name a task runs on: task > agent definition > setting > environment > parent. */
export function chooseModelName(choices: ModelChoices): { name: string; source: ModelSource } | undefined {
  const order: ModelSource[] = ["task", "agent", "setting", "env", "parent"];
  for (const source of order) {
    const value = choices[source]?.trim();
    if (value) return { name: value, source };
  }
  return undefined;
}
