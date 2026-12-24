import { Repeat } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { Button } from "../../ui/index.js";
import { openPage } from "../automations/store.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { exposed, useDiscovery } from "./store.js";
import { newAutomationPrompt } from "../automations/NewAutomation.js";
import { LANGUAGES, packOf, type LocaleCode } from "../locales/index.js";

/** Languages written without spaces between words: their phrases match anywhere in the text. */
const SPACELESS: ReadonlySet<LocaleCode> = new Set(["ja", "zh", "zh-tw", "th"]);
const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
let repeating: RegExp[] | null = null;
/**
 * Phrases that ask for something that repeats ("every morning", "remind me", "jeden Tag", "毎朝"), from
 * every language Crew ships (each pack's `discovery.repeatWords`), so a message is understood in the
 * language it is written in, whatever the window's language is.
 */
export function repeatingPhrases(): RegExp[] {
  return repeating ??= LANGUAGES.flatMap(({ code }) => (packOf(code)["discovery.repeatWords"] ?? "").split("|").map((word) => word.trim()).filter(Boolean)
    .map((word) => SPACELESS.has(code) ? new RegExp(escape(word), "u") : new RegExp(`(?<![\\p{L}\\p{M}])${escape(word)}(?![\\p{L}\\p{M}])`, "iu")));
}

/** The message a turn answered, or "" (a feature's run, a teammate's). */
export function promptOf(turn: Turn): string {
  const start = turn.events.find((event) => event.type === "run_start");
  return start?.type === "run_start" ? start.prompt : "";
}
/** Whether a finished turn asked for something repeating and did not set it up already. */
export function asksToRepeat(turn: Turn): boolean {
  const prompt = promptOf(turn);
  // The message "Make it an automation" itself sent is already the request to set it up.
  if (prompt.startsWith(newAutomationPrompt(""))) return false;
  return repeatingPhrases().some((phrase) => phrase.test(prompt)) && !turn.events.some((event) => event.type === "tool_end" && event.name === "trigger" && !event.isError);
}

/**
 * Under the latest reply to a message that asks for something repeating: one action that turns it into
 * an automation, with the message already written. Shown until automations are reached; on installs that
 * turn hints off it stays out.
 */
export function AutomateAction({ turn, running, view }: { turn: Turn; running: boolean; view: CrewView }) {
  const t = useT();
  const discovery = useDiscovery();
  if (running || !discovery || discovery.hintsOff || exposed(discovery, "automations") || view.turns.at(-1)?.id !== turn.id || !asksToRepeat(turn)) return null;
  return <div className="crew-message-footer">
    <Button size="sm" variant="ghost" icon={<Repeat size={14} />}
      onClick={() => openPage({ filter: null, panel: null, view: "list", editing: { kind: "new", ...view.selected ? { chat: view.selected } : {}, text: promptOf(turn) } })}>
      {t("discovery.makeAutomation")}
    </Button>
  </div>;
}
