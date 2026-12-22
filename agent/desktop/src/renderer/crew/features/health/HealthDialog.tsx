import { useEffect, useState } from "react";
import type { HealthIssue } from "../../../../main/crew/health-scan.js";
import { closeSettings } from "../../../components/SettingsDialog.js";
import { Button, Dialog, EmptyState, SettingsRow } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { useCrewFeatureEvent, useCrewView } from "../../view.js";
import { formatTime, problemOf } from "../shell/api.js";
import { HEALTH, health, nameIn } from "./api.js";

/** What one issue says: its kind as a title, then the facts (no message text exists to show). */
function issueText(issue: HealthIssue, t: ReturnType<typeof useT>): { title: string; detail: string } {
  switch (issue.kind) {
    case "retry_loop": return { title: t("health.issue.retryLoop"), detail: t("health.issue.retryLoopDetail", { tool: issue.tool ?? "", count: String(issue.count ?? 0) }) };
    case "repeat_failure": return { title: t("health.issue.repeat"), detail: t("health.issue.repeatDetail", { tool: issue.tool ?? "", count: String(issue.count ?? 0) }) };
    case "stopped": return { title: t("health.issue.stopped"), detail: t(issue.status === "limit" ? "health.issue.stoppedLimit" : issue.status === "interrupted" ? "health.issue.stoppedInterrupted" : "health.issue.stoppedError") };
    case "costly": return { title: t("health.issue.costly"), detail: t("health.issue.costlyDetail", { credits: String(issue.credits ?? 0) }) };
  }
}

/** The health scan's findings, newest first, each with a link to its chat; Scan now looks again. */
export function HealthDialog({ close }: { close(): void }) {
  const t = useT();
  const view = useCrewView();
  const [issues, setIssues] = useState<HealthIssue[] | null>(null);
  const [note, setNote] = useState("");
  const load = () => void health.issues().then(setIssues, (error) => setNote(problemOf(error)));
  useEffect(load, []);
  useCrewFeatureEvent(HEALTH, "issues", load);
  const scan = () => { setNote(""); void health.scan().then((result) => { setIssues(result.issues); setNote(result.added ? t("health.found", { count: String(result.added) }) : t("health.nothingNew")); }, (error) => setNote(problemOf(error))); };
  return <Dialog title={t("health.title")} width="wide" onClose={close} closeLabel={t("crew.editor.close")}
    footer={<>{issues && issues.length > 0 && <Button onClick={() => void health.clearIssues().then(load)}>{t("health.clear")}</Button>}<Button variant="primary" onClick={scan}>{t("health.scan")}</Button></>}>
    {note && <p role="status" className="settings-lede">{note}</p>}
    {issues && issues.length === 0 && <EmptyState>{t("health.empty")}</EmptyState>}
    {issues && issues.length > 0 && <ul className="crew-health-list" aria-label={t("health.title")}>
      {issues.map((issue) => {
        const { title, detail } = issueText(issue, t);
        return <li key={issue.id} className="crew-health-issue">
          <div className="crew-health-copy">
            <span className="crew-health-title">{title}</span>
            <span className="crew-health-detail">{nameIn(view.roster, issue.chat.kind, issue.chat.id)} · {detail} · <time dateTime={new Date(issue.at).toISOString()}>{formatTime(issue.at)}</time></span>
          </div>
          <Button size="sm" onClick={() => { close(); closeSettings(); view.select(issue.chat); }}>{t("health.openChat")}</Button>
        </li>;
      })}
    </ul>}
  </Dialog>;
}

/** Settings, Help: the health check, with how many issues it holds and a button that opens them. */
export function HealthRow() {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [count, setCount] = useState<number | null>(null);
  const load = () => void health.issues().then((list) => setCount(list.length), () => setCount(null));
  useEffect(load, []);
  useCrewFeatureEvent(HEALTH, "issues", load);
  return <SettingsRow title={t("health.title")} description={count ? t("health.count", { count: String(count) }) : t("health.hint")}>
    <Button onClick={() => setOpen(true)}>{t("health.open")}</Button>
    {open && <HealthDialog close={() => { setOpen(false); load(); }} />}
  </SettingsRow>;
}
