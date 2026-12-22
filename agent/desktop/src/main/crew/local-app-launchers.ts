import { chmod, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";

/**
 * Saved apps on the desktop: a launcher file that opens the app's Crew link (`exp-crew://app/<id>`),
 * so the app starts from the desktop like any other. macOS gets a `.webloc` (a link the system opens
 * with Crew, the link's handler); Linux a `.desktop` link entry. Remove deletes the file again.
 */

/** Each app's last window size, the newest `LIMIT` apps kept. */
export const SIZE_LIMIT = 20;
export interface WindowSize { width: number; height: number }
export function rememberSize(sizes: Record<string, WindowSize>, id: string, size: WindowSize): Record<string, WindowSize> {
  const { [id]: _old, ...rest } = sizes;
  const entries = [...Object.entries(rest), [id, { width: Math.round(size.width), height: Math.round(size.height) }] as const];
  return Object.fromEntries(entries.slice(-SIZE_LIMIT));
}
/** A saved size, when it is one and fits the limits a window allows. */
export function savedSize(sizes: unknown, id: string): WindowSize | null {
  const size = sizes && typeof sizes === "object" ? (sizes as Record<string, unknown>)[id] as Partial<WindowSize> | undefined : undefined;
  const ok = (value: unknown, min: number) => typeof value === "number" && Number.isFinite(value) && value >= min && value <= 10_000;
  return size && ok(size.width, 360) && ok(size.height, 280) ? { width: size.width!, height: size.height! } : null;
}

const xml = (text: string) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
/** The file name and content of an app's launcher on this platform; null where there is none. */
export function launcherFile(platform: NodeJS.Platform, app: { id: string; name: string }): { name: string; content: string } | null {
  const link = `exp-crew://app/${encodeURIComponent(app.id)}`;
  // A name the file system takes on every platform.
  const base = app.name.replace(/[\\/:*?"<>|\p{Cc}]/gu, " ").replace(/\s+/g, " ").trim().slice(0, 60) || "App";
  if (platform === "darwin") return { name: `${base}.webloc`, content: `<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n<plist version="1.0">\n<dict>\n\t<key>URL</key>\n\t<string>${xml(link)}</string>\n</dict>\n</plist>\n` };
  if (platform === "linux") return { name: `${base.replace(/\s/g, "-")}.desktop`, content: `[Desktop Entry]\nType=Link\nName=${base}\nURL=${link}\nIcon=applications-internet\n` };
  return null;
}

/** Writes an app's launcher into `desktop` and returns its path. */
export async function addLauncher(desktop: string, platform: NodeJS.Platform, app: { id: string; name: string }): Promise<string> {
  const file = launcherFile(platform, app);
  if (!file) throw new Error("Desktop launchers work on macOS and Linux.");
  const path = join(desktop, file.name);
  await writeFile(path, file.content, { mode: 0o644 });
  if (platform === "linux") await chmod(path, 0o755);
  return path;
}
export async function removeLauncher(path: string): Promise<void> { await rm(path, { force: true }); }
