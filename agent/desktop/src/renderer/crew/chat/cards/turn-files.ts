import { useSyncExternalStore } from "react";
import type { RunEvent, Turn } from "../../../../shared.js";
import { t } from "../../locales/use-locale.js";

/** A file the bot created or changed in one turn. */
export interface TurnFileChange { path: string; size: number | null; status: "new" | "changed" }

type FilesEvent = Extract<RunEvent, { type: "files" }>;
const lastFiles = (turn: Turn | undefined) => turn?.events.findLast((event): event is FilesEvent => event.type === "files");
const WRITING_TOOLS = new Set(["write", "edit"]);
const hidden = (path: string) => path.split(/[\\/]/).some((part) => part.startsWith("."));
const clean = (path: string) => path.replace(/^\.\//, "");

/**
 * Files created or changed in `turn`: the difference between its last `files` listing and the
 * previous turn's, plus every path a write or edit call touched. Dot folders (secrets) never show.
 */
export function turnFileChanges(turn: Turn, previous: Turn | undefined): TurnFileChange[] {
  const now = lastFiles(turn);
  const before = lastFiles(previous);
  const sizes = new Map(now?.files.map((file) => [file.path, file.size]) ?? []);
  const earlier = new Map(before?.files.map((file) => [file.path, file.size]) ?? []);
  const changes = new Map<string, TurnFileChange>();
  // Without an earlier listing (an interrupted turn), only the paths the tools name count; the first turn has nothing before it.
  if (now && (before || !previous)) for (const [path, size] of sizes) {
    const was = earlier.get(path);
    if (was === undefined) changes.set(path, { path, size, status: "new" });
    else if (was !== size) changes.set(path, { path, size, status: "changed" });
  }
  const started = new Map<string, Record<string, unknown>>();
  for (const event of turn.events) {
    if (event.type === "tool_start" && WRITING_TOOLS.has(event.name)) started.set(event.id, event.args);
    if (event.type !== "tool_end" || event.isError) continue;
    const args = started.get(event.id);
    const raw = args?.path ?? args?.file_path;
    if (typeof raw !== "string" || !raw || raw.startsWith("/")) continue;
    const path = clean(raw);
    if (changes.has(path) || (now && !sizes.has(path) && !hidden(path))) continue;
    changes.set(path, { path, size: sizes.get(path) ?? null, status: earlier.has(path) ? "changed" : before ? "new" : "changed" });
  }
  return [...changes.values()].filter((change) => !hidden(change.path)).sort((a, b) => a.path.localeCompare(b.path));
}

/** "12 KB" */
export function fileSize(bytes: number | null): string {
  if (bytes === null) return "";
  if (bytes < 1024) return t("chatui.size.b", { n: String(bytes) });
  if (bytes < 1024 * 1024) return t("chatui.size.kb", { n: Math.round(bytes / 1024) });
  return t("chatui.size.mb", { n: (bytes / 1024 / 1024).toFixed(1) });
}

// The file open beside the chat. One per window: any card can open it; the pane the builder places shows it.
let open: { conversationId: string; path: string } | null = null;
const listeners = new Set<() => void>();
const notify = () => { for (const listener of listeners) listener(); };

/** Opens `path` of a conversation's folder in the pane beside the chat. */
export function openFilePane(conversationId: string, path: string): void { open = { conversationId, path }; notify(); }
/** Closes the pane. */
export function closeFilePane(): void { open = null; notify(); }
/** The file open beside the chat of `conversationId`, or null. */
export function useFilePaneTarget(conversationId: string | null): string | null {
  const target = useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => open, () => null);
  return target && target.conversationId === conversationId ? target.path : null;
}
