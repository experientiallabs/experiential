import { MAX_SOUL_BYTES, type CrewBot } from "../../../shared.js";
import type { SettingsSectionId } from "./sections.js";

const encoder = new TextEncoder();
/** UTF-8 bytes, the unit the instructions limit is in. */
export const byteLength = (text: string) => encoder.encode(text).length;
export const overSoulLimit = (text: string) => byteLength(text) > MAX_SOUL_BYTES;
/** Tokens are estimated at four bytes each. */
export const tokenEstimate = (bytes: number) => Math.round(bytes / 4);
export const formatCount = (value: number) => value.toLocaleString("en-US");

/** A step of "Setup ideas": jumps to a section, or to the bot panel's Library. */
export interface SetupStep { label: string; target: SettingsSectionId | "library" }

/** The setup steps a bot has not done yet. */
export function setupSteps(bot: CrewBot, connectedApps: number): SetupStep[] {
  const steps: SetupStep[] = [];
  if (!bot.role.trim()) steps.push({ label: "Give it a role", target: "identity" });
  if (!bot.personality.trim()) steps.push({ label: "Write its standing instructions", target: "instructions" });
  if (bot.settings.folder.kind === "private") steps.push({ label: "Choose a working folder", target: "folder" });
  if (!connectedApps) steps.push({ label: "Connect the apps it needs", target: "library" });
  return steps;
}

/** What a bot can reach: its folder, apps and the browser. */
export function reachLines(bot: CrewBot, apps: readonly string[], browser: boolean): string[] {
  const folder = bot.settings.folder;
  const lines = [folder.kind === "project" ? `Works in ${folder.path}` : "Works in its private folder"];
  if (apps.length) lines.push(`Can use ${apps.length === 1 ? "1 connected app" : `${apps.length} connected apps`}: ${apps.join(", ")}`);
  if (browser) lines.push("Can use your browser");
  return lines;
}

/** What a bot won't do, from its settings. */
export function wontLines(bot: CrewBot, connectedApps: number): string[] {
  const lines: string[] = [];
  if (!connectedApps) lines.push("Has no connected apps.");
  if (bot.settings.approval.level === "ask") lines.push("Asks before using a tool for the first time in each conversation.");
  if (bot.settings.approval.level === "edits") lines.push("Asks before running a command or using an app for the first time in each conversation.");
  lines.push("Can't start work on its own.");
  if (bot.paused) lines.push("Starts no work while paused.");
  return lines;
}

/** "just now", "5 min ago", "3 h ago", "yesterday", "Mar 4". */
export function relativeTime(at: number, now = Date.now()): string {
  const minutes = Math.floor((now - at) / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  if (minutes < 24 * 60) return `${Math.floor(minutes / 60)} h ago`;
  if (minutes < 48 * 60) return "yesterday";
  return new Date(at).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

/** The first lines of the instructions for the overview, and whether there is more. */
export function firstLines(text: string, lines = 3): { text: string; more: boolean } {
  const all = text.trim().split("\n");
  return { text: all.slice(0, lines).join("\n"), more: all.length > lines };
}
