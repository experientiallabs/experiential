import { Square } from "lucide-react";
import { useEffect, useState } from "react";
import { Button, type Status, StatusDot } from "../../../ui/index.js";
import { durationText } from "../../automations/logic.js";
import { currentLocale, useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useAssignmentRecords } from "../assignments/HandOffCard.js";
import { approvalsElsewhere, ENDED_LINE_MS, liveLine, type LiveKind } from "./live-model.js";

const DOT: Record<LiveKind, Status> = { working: "working", queued: "off", asking: "waiting", answered: "on", outOfTime: "error", failed: "error", stopped: "off" };
const names = (list: readonly string[]) => new Intl.ListFormat(currentLocale(), { type: "conjunction" }).format(list);

/** Now, every second while `on`: the elapsed time on a working line and when an ended line goes away. */
function useClock(on: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!on) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [on]);
  return now;
}

/**
 * Above the message box while the lead's teammates work on its request: who asked whom and how it
 * stands ("Nova is asking Orin, working, 12 s"), then how it ended ("Orin answered in 12 s") for a
 * short while. Stop stops the lead's run, which cancels the hand-offs it made.
 */
function TeamLine({ view }: { view: CrewView }) {
  const t = useT();
  const records = useAssignmentRecords(view.conversationId);
  const recent = records.some((record) => record.endedAt === undefined || Date.now() - record.endedAt < ENDED_LINE_MS);
  const now = useClock(recent);
  const line = liveLine(records, now);
  if (!line || !view.conversationId) return null;
  const conversationId = view.conversationId;
  const running = view.state.active.some((run) => run.conversationId === conversationId);
  const open = line.kind === "working" || line.kind === "queued" || line.kind === "asking";
  const status = line.kind === "working" ? t("teams.live.working", { time: durationText(now - line.since) })
    : line.kind === "queued" ? t("teams.live.queued") : t("teams.live.question");
  const ended = line.kind === "answered" ? t("teams.live.answered", { name: line.names[0]!, time: durationText((line.seconds ?? 0) * 1000) })
    : line.kind === "outOfTime" ? t("teams.live.outOfTime", { name: line.names[0]! })
    : line.kind === "failed" ? t("teams.live.failed", { name: line.names[0]! }) : t("teams.live.stopped", { name: line.names[0]! });
  return <section className="crew-live-line" role="region" aria-label={t("teams.live.region")} data-kind={line.kind}>
    <StatusDot status={DOT[line.kind]} />
    <span className="min-w-0 flex-1 truncate" role="status">
      {open ? <>{t("teams.live.asking", { lead: line.lead, names: names(line.names) })}<span className="crew-live-status">{status}</span></> : ended}
    </span>
    {open && running && <Button size="sm" variant="ghost" icon={<Square size={12} />} aria-label={t("teams.live.stopLabel")} onClick={() => void window.desktop.stop(conversationId)}>
      {t("voice.common.stop")}
    </Button>}
  </section>;
}

/** "Waiting on your approval in Nova, Orin": a channel this chat sent words into now needs the person there. */
function ApprovalElsewhere({ view }: { view: CrewView }) {
  const t = useT();
  const waiting = approvalsElsewhere(view.turns, view.roster, view.bot?.id, view.reviews, view.conversationId);
  if (!waiting.length) return null;
  return <>{waiting.map((channel) => <button key={channel.id} type="button" className="crew-live-line crew-live-elsewhere" onClick={() => view.select({ kind: "channel", id: channel.id })}>
    <StatusDot status="waiting" />
    <span className="min-w-0 flex-1 truncate text-start">{t("teams.live.approvalElsewhere", { name: channel.name })}</span>
    <span className="crew-live-status">{t("teams.live.open")}</span>
  </button>)}</>;
}

/** Everything the team is doing for this chat, above its message box. */
export function TeamActivity({ view }: { view: CrewView }) {
  return <><ApprovalElsewhere view={view} /><TeamLine view={view} /></>;
}
