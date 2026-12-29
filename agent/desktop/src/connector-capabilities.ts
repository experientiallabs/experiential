/**
 * What an MCP server can do, read from its declaration without running it, and what changed between
 * two declarations or two tool lists. Renderer-safe: no Node imports. Values of variables and headers
 * are never part of it, only their names.
 */
import type { CustomServerSpec } from "./connector-spec.js";

/** The whole command a server starts (or the address it connects to) and the names it receives. */
export interface ServerCapabilities { command?: string; url?: string; env: string[]; headers: string[] }

/** One difference a person reviews before a changed server runs again. */
export type CapabilityChange =
  | { kind: "command"; before?: string; after: string }
  | { kind: "url"; before?: string; after: string }
  | { kind: "env" | "headers"; added: string[]; removed: string[] };

/** How a server's tools changed since it last connected: names only. */
export interface ToolChanges { added: string[]; removed: string[]; changed: string[]; at: number }

export function serverCapabilities(spec: Pick<CustomServerSpec, "transport" | "command" | "args" | "url" | "env" | "headers">): ServerCapabilities {
  return {
    ...(spec.transport === "stdio" ? { command: [spec.command ?? "", ...(spec.args ?? [])].join(" ") } : { url: spec.url ?? "" }),
    env: Object.keys(spec.env ?? {}).sort(), headers: Object.keys(spec.headers ?? {}).sort(),
  };
}

/** What `after` can do that `before` could not, or differently; empty when nothing a person would judge changed. */
export function capabilityDelta(before: ServerCapabilities | undefined, after: ServerCapabilities): CapabilityChange[] {
  const changes: CapabilityChange[] = [];
  if (after.command !== undefined && after.command !== before?.command) changes.push({ kind: "command", ...(before?.command !== undefined ? { before: before.command } : {}), after: after.command });
  if (after.url !== undefined && after.url !== before?.url) changes.push({ kind: "url", ...(before?.url !== undefined ? { before: before.url } : {}), after: after.url });
  for (const kind of ["env", "headers"] as const) {
    const was = new Set(before?.[kind] ?? []), now = new Set(after[kind]);
    const added = [...now].filter((name) => !was.has(name)), removed = [...was].filter((name) => !now.has(name));
    if (added.length || removed.length) changes.push({ kind, added, removed });
  }
  return changes;
}

/** The difference between two tool lists given as name to digest; null when nothing changed. */
export function toolChanges(before: Readonly<Record<string, string>>, after: Readonly<Record<string, string>>, at: number): ToolChanges | null {
  const added = Object.keys(after).filter((name) => !Object.hasOwn(before, name)).sort();
  const removed = Object.keys(before).filter((name) => !Object.hasOwn(after, name)).sort();
  const changed = Object.keys(after).filter((name) => Object.hasOwn(before, name) && before[name] !== after[name]).sort();
  return added.length || removed.length || changed.length ? { added, removed, changed, at } : null;
}
