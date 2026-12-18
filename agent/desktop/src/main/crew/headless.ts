import type { CrewChat } from "../../shared.js";

/**
 * `exp-code crew serve` starts the Crew app with this switch: no window, the single-instance lock,
 * and the control socket only. Questions have fixed answers there: a tool request waits (callers
 * see `needs_input`), and pairing is refused except for the key the launcher registered
 * (control-host.ts, `EXP_CODE_CREW_SERVE_KEY`). SIGTERM and SIGINT quit it cleanly.
 */
export const CREW_HEADLESS_SWITCH = "crew-headless";

export interface HeadlessFacts { hasSwitch(name: string): boolean }

/** Whether this start is headless; throws when the switch is used outside Crew. */
export function crewHeadless(commandLine: HeadlessFacts, variant: string): boolean {
  if (!commandLine.hasSwitch(CREW_HEADLESS_SWITCH)) return false;
  if (variant !== "crew") throw new Error("--crew-headless needs EXP_CODE_DESKTOP_VARIANT=crew. Start it with exp-code crew serve.");
  return true;
}

/** What a Crew run's environment names as its speaker: a bot's id, or `channel:<id>` (control-admin.ts reads both). */
export function crewBotIdFor(chat: CrewChat | null): string | undefined {
  if (!chat) return undefined;
  return chat.kind === "bot" ? chat.id : `channel:${chat.id}`;
}

/** Quits through the app's own quit path, so the socket and runs close in order. */
export function quitOnSignals(quit: () => void, on: (signal: "SIGTERM" | "SIGINT", listener: () => void) => void = (signal, listener) => process.on(signal, listener)): void {
  let asked = false;
  const once = () => { if (!asked) { asked = true; quit(); } };
  on("SIGTERM", once);
  on("SIGINT", once);
}
