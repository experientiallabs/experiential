import type { ConversationMeta, RunLink } from "./crew-chat-types.js";

/** Pure branch arithmetic over a conversation's runs, shared by the host and the transcript. */

export function emptyMeta(): ConversationMeta {
  return { links: {}, active: null, pinned: null, reactions: {}, forks: {}, lastSeen: null, summaries: {}, next: null };
}

/**
 * Every run's link. Runs started before Crew recorded links (or by another path that did not)
 * follow the run before them in the conversation.
 */
export function linksOf(runs: readonly string[], meta: ConversationMeta): Map<string, RunLink> {
  const links = new Map<string, RunLink>();
  runs.forEach((run, index) => links.set(run, meta.links[run] ?? { parent: index > 0 ? runs[index - 1]! : null }));
  return links;
}

/** The newest run under `run`, following the most recently started child at each step. */
export function newestLeaf(runs: readonly string[], meta: ConversationMeta, run: string): string {
  const links = linksOf(runs, meta);
  const order = new Map(runs.map((id, index) => [id, index]));
  let current = run;
  for (let guard = 0; guard < runs.length; guard += 1) {
    const children = runs.filter((id) => links.get(id)?.parent === current);
    if (!children.length) break;
    current = children.reduce((best, id) => (order.get(id)! > order.get(best)! ? id : best));
  }
  return current;
}

/** The runs on screen, oldest first: from the active run back to the first. */
export function activePath(runs: readonly string[], meta: ConversationMeta): string[] {
  if (!runs.length) return [];
  const links = linksOf(runs, meta);
  const end = meta.active && links.has(meta.active) ? newestLeaf(runs, meta, meta.active) : newestLeaf(runs, meta, runs[0]!);
  const path: string[] = [];
  const seen = new Set<string>();
  for (let current: string | null = end; current && !seen.has(current); current = links.get(current)?.parent ?? null) {
    seen.add(current);
    path.push(current);
  }
  return path.reverse();
}

/** The versions of a message: runs that follow the same run, oldest first. */
export function siblings(runs: readonly string[], meta: ConversationMeta, run: string): string[] {
  const links = linksOf(runs, meta);
  const parent = links.get(run)?.parent ?? null;
  return runs.filter((id) => (links.get(id)?.parent ?? null) === parent);
}

/** `<runId>:user` or `<runId>:bot`: how reactions, pins and forks name one message. */
export function messageKey(runId: string, side: "user" | "bot"): string {
  return `${runId}:${side}`;
}
