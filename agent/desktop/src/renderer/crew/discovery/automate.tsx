import { Repeat } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { Button } from "../../ui/index.js";
import { openPage } from "../automations/store.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { exposed, useDiscovery } from "./store.js";

/** Words that ask for something that repeats ("every morning", "remind me", "weekly"). English for now; other languages see the page's own New. */
const REPEATING = /\b(every|each)\s+(day|morning|evening|night|week|weekday|month|hour|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|\b(daily|weekly|monthly|hourly)\b|\bremind me\b/i;

/** The message a turn answered, or "" (a feature's run, a teammate's). */
export function promptOf(turn: Turn): string {
  const start = turn.events.find((event) => event.type === "run_start");
  return start?.type === "run_start" ? start.prompt : "";
}
/** Whether a finished turn asked for something repeating and did not set it up already. */
export function asksToRepeat(turn: Turn): boolean {
  return REPEATING.test(promptOf(turn)) && !turn.events.some((event) => event.type === "tool_end" && event.name === "trigger" && !event.isError);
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
