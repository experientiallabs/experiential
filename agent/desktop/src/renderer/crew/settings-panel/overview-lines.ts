import { MAX_SOUL_BYTES, type CrewBot } from "../../../shared.js";
import { t } from "../locales/use-locale.js";

const encoder = new TextEncoder();
/** UTF-8 bytes, the unit the instructions limit is in. */
export const byteLength = (text: string) => encoder.encode(text).length;
export const overSoulLimit = (text: string) => byteLength(text) > MAX_SOUL_BYTES;
/** Tokens are estimated at four bytes each. */
export const tokenEstimate = (bytes: number) => Math.round(bytes / 4);
export const formatCount = (value: number) => value.toLocaleString("en-US");

/** What a bot can reach: its folder, apps and the browser. */
export function reachLines(bot: CrewBot, apps: readonly string[], browser: boolean): string[] {
  const folder = bot.settings.folder;
  const lines = [folder.kind === "project" ? t("shellui.overview.worksIn", { path: folder.path }) : t("shellui.overview.worksPrivate")];
  if (apps.length) lines.push(t("shellui.overview.canUseApps", { count: apps.length, apps: apps.join(", ") }));
  if (browser) lines.push(t("shellui.overview.canUseBrowser"));
  return lines;
}

/** "just now", "5 min ago", "3 h ago", "yesterday", "Mar 4". */
export function relativeTime(at: number, now = Date.now()): string {
  const minutes = Math.floor((now - at) / 60_000);
  if (minutes < 1) return t("shellui.time.justNow");
  if (minutes < 60) return t("shellui.time.minutesAgo", { count: minutes });
  if (minutes < 24 * 60) return t("shellui.time.hoursAgo", { count: Math.floor(minutes / 60) });
  if (minutes < 48 * 60) return t("shellui.time.yesterday");
  return new Date(at).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}
