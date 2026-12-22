import { useState } from "react";
import { ListChecks } from "lucide-react";
import type { Turn } from "../../../../shared.js";
import type { RunRecord } from "../../../../main/crew-features/shell/ledger.js";
import type { CrewView } from "../../slots/types.js";
import { useT } from "../../locales/use-locale.js";
import { TraceDialog } from "./TraceDialog.js";

/** Below this many tool calls the turn's own activity line already says it all. */
const DIGEST_FROM = 3;

/** The run a finished turn was, as the trace reads it. */
function recordOf(turn: Turn, view: CrewView): RunRecord | null {
  const chat = view.selected;
  if (!chat || !view.conversationId) return null;
  const start = turn.events.find((event) => event.type === "run_start");
  const end = turn.events.findLast((event) => event.type === "run_end");
  const botId = view.bot?.id ?? view.channel?.leadId;
  if (!botId || !start || end?.type !== "run_end") return null;
  return { runId: turn.id, conversationId: view.conversationId, chat, botId, startedAt: start.ts, endedAt: end.ts, status: end.status,
    credits: 0, turns: turn.events.filter((event) => event.type === "turn").length, models: start.type === "run_start" ? [start.model] : [] };
}

/** One quiet line under a finished turn that used several tools: how many steps and files, with View trace. */
export function TurnDigest({ turn, running, view }: { turn: Turn; running: boolean; view: CrewView }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  if (running) return null;
  const steps = turn.events.filter((event) => event.type === "tool_start").length;
  const record = steps >= DIGEST_FROM ? recordOf(turn, view) : null;
  if (!record) return null;
  const files = turn.events.findLast((event) => event.type === "files");
  const changed = files?.type === "files" ? files.files.length : 0;
  return <div className="insights-digest">
    <ListChecks size={13} aria-hidden="true" />
    <span>{t("chatActions.digest", { steps, files: changed })}</span>
    <button type="button" className="crew-card-link" onClick={() => setOpen(true)}>{t("chatActions.viewTrace")}</button>
    {open && <TraceDialog run={record} bots={view.roster.bots} close={() => setOpen(false)} />}
  </div>;
}
