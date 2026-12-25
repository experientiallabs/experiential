import { openSidePane } from "../../slots/side-panes.js";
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
 * Files the person attached to this turn's message are theirs: they count only when the bot then wrote them.
 */
export function turnFileChanges(turn: Turn, previous: Turn | undefined, normalizePath?: (raw: string) => string | null): TurnFileChange[] {
  const now = lastFiles(turn);
  const before = lastFiles(previous);
  const sizes = new Map(now?.files.map((file) => [file.path, file.size]) ?? []);
  const earlier = new Map(before?.files.map((file) => [file.path, file.size]) ?? []);
  const changes = new Map<string, TurnFileChange>();
  const attached = new Set(turn.events.flatMap((event) => event.type === "run_start" ? event.attachments.map(clean) : []));
  // Without an earlier listing (an interrupted turn), only the paths the tools name count; the first turn has nothing before it.
  if (now && (before || !previous)) for (const [path, size] of sizes) {
    if (attached.has(path)) continue;
    const was = earlier.get(path);
    if (was === undefined) changes.set(path, { path, size, status: "new" });
    else if (was !== size) changes.set(path, { path, size, status: "changed" });
  }
  const started = new Map<string, Record<string, unknown>>();
  for (const event of turn.events) {
    if (event.type === "tool_start" && WRITING_TOOLS.has(event.name.toLowerCase())) started.set(event.id, event.args);
    if (event.type !== "tool_end" || event.isError) continue;
    const args = started.get(event.id);
    const raw = args?.path ?? args?.file_path;
    // A cloud session names its files under its workspace root: `normalizePath` makes them workspace paths.
    const named = typeof raw === "string" && raw ? normalizePath ? normalizePath(raw) : raw.startsWith("/") ? null : raw : null;
    if (!named) continue;
    const path = clean(named);
    if (changes.has(path) || (now && !sizes.has(path) && !hidden(path))) continue;
    changes.set(path, { path, size: sizes.get(path) ?? null, status: earlier.has(path) || attached.has(path) ? "changed" : before ? "new" : "changed" });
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

/** The side pane (`slots/side-panes.ts`) that shows a file of a chat's folder; `FilePane.tsx` registers it. */
export const FILE_PANE = "chat-file";
/** What the file pane shows: a path of the conversation's folder. */
export interface FilePanePayload { path: string }

/** Opens `path` of a conversation's folder in the pane beside the chat (one pane per conversation, remembered). */
export function openFilePane(conversationId: string, path: string): void { openSidePane(conversationId, FILE_PANE, { path } satisfies FilePanePayload); }
