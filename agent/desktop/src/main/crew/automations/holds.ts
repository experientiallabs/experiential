import { formatInstant } from "./schedule.js";
import type { AutomationRun, RunHold } from "./types.js";

const credits = (value: number) => `${Math.round(value * 100) / 100} credit${value === 1 ? "" : "s"}`;
const window = (period: RunHold["period"]) => period === "day" ? "daily " : period === "month" ? "monthly " : "";

/**
 * A-1124: why the app kept a run from starting, as one plain line, such as "this bot's daily usage
 * cap (500 credits) is reached. Runs start again tomorrow 12:00 AM".
 */
export function holdText(hold: RunHold, chatKind: "bot" | "channel", timeZone: string, now: number): string {
  const again = hold.resetsAt ? `. Runs start again ${formatInstant(hold.resetsAt, timeZone, now)}` : "";
  const cap = hold.credits !== undefined ? ` (${credits(hold.credits)})` : "";
  switch (hold.reason) {
    case "all-paused": return "all bots are paused";
    case "paused": return chatKind === "bot" ? "this bot is paused" : "the bot that answers here is paused";
    case "cap": return `${chatKind === "bot" ? "this bot's" : "the answering bot's"} ${window(hold.period)}usage cap${cap} is reached${again}`;
    case "app-cap": return `the app's ${window(hold.period)}usage cap${cap} is reached${again}`;
    case "channel-cap": return `this channel's ${window(hold.period)}usage cap${cap} is reached${again}`;
  }
}

/** A hold line as a run's detail: "This bot's daily usage cap ... is reached." (the history adds "Skipped"). */
export const sentenceOf = (text: string) => `${text.charAt(0).toUpperCase()}${text.slice(1)}.`;

/** The runs skipped for a hold since the automation last ran: the newest first one tells why. */
export function heldStreak(runs: readonly AutomationRun[]): AutomationRun[] {
  const streak: AutomationRun[] = [];
  for (const run of [...runs].reverse()) {
    if (run.status === "missed") continue;
    if (run.status !== "skipped" || !run.hold) break;
    streak.push(run);
  }
  return streak;
}

/** "Skipped 3 runs: this bot's daily usage cap (500 credits) is reached. Runs start again ...". */
export function heldSummary(runs: readonly AutomationRun[], timeZone: string, now: number): string | null {
  const streak = heldStreak(runs);
  const newest = streak[0];
  if (!newest?.hold) return null;
  return `Skipped ${streak.length} run${streak.length === 1 ? "" : "s"}: ${holdText(newest.hold, newest.chat.kind, timeZone, now)}.`;
}
