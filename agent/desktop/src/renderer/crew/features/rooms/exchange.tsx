import type { RunEvent } from "../../../../shared.js";
import { Markdown } from "../../../components/Markdown.js";
import { useT } from "../../locales/use-locale.js";
import type { HandOffItem } from "../assignments/HandOffCard.js";
import type { HandoffState } from "./handoff-model.js";

/** The tools a teammate used on one task, from the subagent call's own report ("Usage: ...; tools: read, bash"). */
export function toolsUsed(events: readonly RunEvent[], callId: string, index: number): string[] {
  let output = "";
  for (const event of events) if ((event.type === "tool_update" || event.type === "tool_end") && event.id === callId) output = event.output;
  const section = output.split(/^## Subagent \d+: /m).slice(1)[index] ?? "";
  const line = /^Usage: .*?; tools: (.+)$/m.exec(section)?.[1] ?? "";
  return [...new Set(line.split(",").map((name) => name.trim()).filter(Boolean))];
}

const clock = (at: number) => new Date(at).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });

/**
 * One hand-off as the teammate lived it: the task it was given, when it started, the tools it used,
 * what it asked, and its reply; or, while there is nothing to show yet, why (waiting its turn,
 * working, no reply, could not finish).
 */
export function Exchange({ lead, name, task, state, record, tools, answer, problem }: {
  lead: string; name: string; task: string; state: HandoffState; record?: HandOffItem; tools: string[]; answer: string; problem?: string;
}) {
  const t = useT();
  const started = record?.record?.startedAt;
  const ended = record?.record?.endedAt;
  const empty = state === "queued" ? t("teams.exchange.queued", { name })
    : state === "working" || state === "waiting" ? t("teams.exchange.working", { name })
    : state === "failed" ? t("teams.exchange.failed", { name })
    : state === "stopped" ? t("teams.exchange.stopped", { name }) : t("teams.exchange.empty", { name });
  return <ol className="crew-exchange" aria-label={t("teams.exchange.label", { name })}>
    <li><span className="crew-exchange-who">{lead}</span><span className="crew-exchange-text">{task}</span></li>
    {started !== undefined && <li className="crew-exchange-note">{t("teams.exchange.started", { name, time: clock(started) })}</li>}
    {tools.length > 0 && <li className="crew-exchange-note">{t("teams.exchange.tools", { name, tools: tools.join(", ") })}</li>}
    {record?.question && <li><span className="crew-exchange-who">{name}</span><span className="crew-exchange-text">{record.question}</span></li>}
    {answer ? <li><span className="crew-exchange-who">{name}</span><div className="crew-exchange-text"><Markdown content={answer} /></div></li>
      : <li className="crew-exchange-note" role="status">{empty}</li>}
    {state === "failed" && problem && <li className="crew-exchange-note">{problem.replace(/^\d{3} \([^)]*\):\s*/, "")}</li>}
    {ended !== undefined && answer && <li className="crew-exchange-note">{t("teams.exchange.ended", { time: clock(ended) })}</li>}
  </ol>;
}
