import type { FilesActivity, FilesActor, FilesEntry } from "../../../../main/crew-features/files-types.js";

/** Words for sizes, times and who changed a file. */

export function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(bytes < 10 * 1024 ? 1 : 0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function formatWhen(at: number, now = Date.now()): string {
  const seconds = Math.max(0, Math.round((now - at) / 1000));
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86_400) return `${Math.floor(seconds / 3600)} h ago`;
  const date = new Date(at);
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric", ...(date.getFullYear() !== new Date(now).getFullYear() ? { year: "numeric" } : {}) });
}

export const actorName = (by: FilesActor) => by.kind === "person" ? "You" : by.name;

const VERB: Record<FilesActivity["action"], string> = { created: "created", changed: "changed", deleted: "deleted", uploaded: "uploaded", renamed: "renamed", folder: "made the folder" };

/** "Nova changed plan.md" for the activity list. */
export function describeActivity(entry: FilesActivity): string {
  if (entry.action === "renamed" && entry.from) return `${actorName(entry.by)} renamed ${entry.from} to ${entry.path}`;
  return `${actorName(entry.by)} ${VERB[entry.action]} ${entry.path}`;
}

/** "Changed by Nova · 3 min ago", or the file's own time when nobody was seen changing it. */
export function changedLine(file: FilesEntry): string {
  if (!file.last) return formatWhen(file.modified);
  const verb = file.last.action === "uploaded" ? "Uploaded" : file.last.action === "created" ? "Made" : "Changed";
  return `${verb} by ${actorName(file.last.by)} · ${formatWhen(file.last.at)}`;
}

export const baseName = (path: string) => path.split("/").at(-1) ?? path;

/** The row's second line: who changed it and when, and "Not shared" when no reply in its chat named it. */
export function rowMeta(file: FilesEntry): string {
  return `${changedLine(file)}${file.shared === false ? " · Not shared" : ""}`;
}
export const NOT_SHARED_HINT = "No reply in this chat named this file. Ask the bot to share it in the chat.";
