import type { FilesActivity, FilesActor, FilesEntry } from "../../../../main/crew-features/files-types.js";
import { t } from "../../locales/use-locale.js";

/** Words for sizes, times and who changed a file. */

export function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(bytes < 10 * 1024 ? 1 : 0)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  return `${(bytes / 1024 / 1024 / 1024).toFixed(1).replace(/\.0$/, "")} GB`;
}

export function formatWhen(at: number, now = Date.now()): string {
  const seconds = Math.max(0, Math.round((now - at) / 1000));
  if (seconds < 60) return t("knowledge.justNow");
  if (seconds < 3600) return t("knowledge.files.minutesAgo", { count: Math.floor(seconds / 60) });
  if (seconds < 86_400) return t("knowledge.files.hoursAgo", { count: Math.floor(seconds / 3600) });
  const date = new Date(at);
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric", ...(date.getFullYear() !== new Date(now).getFullYear() ? { year: "numeric" } : {}) });
}

export const actorName = (by: FilesActor) => by.kind === "person" ? t("knowledge.files.you") : by.name;

const DID: Record<FilesActivity["action"], string> = {
  created: "knowledge.files.did.created", changed: "knowledge.files.did.changed", deleted: "knowledge.files.did.deleted",
  uploaded: "knowledge.files.did.uploaded", renamed: "knowledge.files.did.renamed", folder: "knowledge.files.did.folder",
};

/** "Nova changed plan.md" for the activity list. */
export function describeActivity(entry: FilesActivity): string {
  if (entry.action === "renamed" && entry.from) return t("knowledge.files.did.renamedFrom", { who: actorName(entry.by), from: entry.from, path: entry.path });
  return t(DID[entry.action], { who: actorName(entry.by), path: entry.path });
}

/** "Changed by Nova · 3 min ago", or the file's own time when nobody was seen changing it. */
export function changedLine(file: FilesEntry): string {
  if (!file.last) return formatWhen(file.modified);
  const key = file.last.action === "uploaded" ? "knowledge.files.by.uploaded" : file.last.action === "created" ? "knowledge.files.by.created" : "knowledge.files.by.changed";
  return t(key, { who: actorName(file.last.by), when: formatWhen(file.last.at) });
}

export const baseName = (path: string) => path.split("/").at(-1) ?? path;

/** The row's second line: who changed it and when, and "Not shared" when no reply in its chat named it. */
export function rowMeta(file: FilesEntry): string {
  return file.shared === false ? `${changedLine(file)} · ${t("knowledge.files.notShared")}` : changedLine(file);
}
export const notSharedHint = () => t("knowledge.files.notSharedHint");
