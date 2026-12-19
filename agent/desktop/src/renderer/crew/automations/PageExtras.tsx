/** The page's low-credit line (A-1024), health report (A-1135) and idle-folder storage section (A-1157..1159). */
import { useEffect, useState } from "react";
import { Button, Dialog, StatusDot } from "../../ui/index.js";
import type { AutomationsSnapshot, HealthReport, ReclaimMode } from "../../../main/crew/automations/types.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { bytesText, chatName, dueSoon, problemText, type Entry } from "./logic.js";
import { act, api, showToast, useAutomations } from "./store.js";
import { fieldClass, LinkButton, Segmented } from "./ui.js";

/** Below this many credits, automations due today may stop. */
export const LOW_CREDITS = 100;

/** One line when credits are low and something is due within a day. */
export function LowCredits({ entries, now, readOnly }: { entries: Entry[]; now: number; readOnly: boolean }) {
  const t = useT();
  const [balance, setBalance] = useState<number | null>(null);
  useEffect(() => {
    let current = true;
    window.desktop.accountUsage().then((usage) => { if (current) setBalance(usage.balanceCredits); }, () => { if (current) setBalance(null); });
    return () => { current = false; };
  }, [entries.length]);
  const due = dueSoon(entries, now);
  if (balance === null || balance >= LOW_CREDITS || !due.length) return null;
  const ids = due.map((entry) => entry.id);
  return <p role="status" className="flex flex-wrap items-center gap-2 text-danger">{t("automations.extras.lowCredits", { count: Math.max(0, Math.floor(balance)) })}
    <LinkButton tone="accent" onClick={() => void window.desktop.openCredits().catch(() => {})}>{t("automations.fix.credits")}</LinkButton>
    <LinkButton disabled={readOnly} onClick={() => void act(() => api.setAllEnabled(ids, false)).then(
      () => showToast(t("automations.extras.pausedDue", { count: ids.length }), () => act(() => api.setAllEnabled(ids, true))), (error) => showToast(problemText(error)))}>{t("automations.extras.pauseDue")}</LinkButton>
  </p>;
}

const levelStatus = { ok: "on", warning: "waiting", problem: "error" } as const;
const WEEK = 7 * 24 * 3_600_000;
/** S7: four facts from the snapshot, one muted line, then each automation that has something to say. */
export function HealthDialog({ close, open }: { close: () => void; open: (id: string) => void }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const [report, setReport] = useState<HealthReport | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => { void api.health().then(setReport, (error) => setProblem(problemText(error))); }, []);
  const order = { problem: 0, warning: 1, ok: 2 } as const;
  const week = snapshot ? snapshot.runs.filter((run) => (run.endedAt ?? run.dueAt) >= snapshot.now - WEEK) : [];
  const facts = snapshot ? [
    [t("automations.health.done"), week.filter((run) => run.status === "done").length],
    [t("automations.health.failed"), week.filter((run) => run.status === "failed" || run.status === "limit").length],
    [t("automations.health.missed"), week.filter((run) => run.status === "missed").length],
    [t("automations.health.waits"), snapshot.waits.length],
  ] as const : [];
  const on = snapshot?.automations.filter((entry) => entry.enabled).length ?? 0;
  return <Dialog title={t("automations.page.health")} onClose={close} width="wide" className="w-[min(600px,calc(100vw-48px))]!">
    <div className="flex flex-col gap-5 text-xs">
      {problem ? <p role="alert" className="text-danger">{problem}</p> : !report || !snapshot ? <p className="text-muted">{t("automations.extras.checking")}</p> : <>
        <div>
          <dl className="grid grid-cols-4 gap-3 max-[560px]:grid-cols-2">{facts.map(([label, value]) => <div key={label} className="flex flex-col gap-0.5">
            <dt className="text-muted">{label}</dt><dd className="text-[20px] font-semibold leading-[26px] tabular-nums">{value.toLocaleString()}</dd></div>)}</dl>
          <p className="mt-2 text-muted">{t("automations.health.footnote", { on, paused: snapshot.automations.length - on })}</p>
        </div>
        {report.automations.length > 0 && <div className="flex flex-col border-t border-line pt-3">{[...report.automations].sort((a, b) => order[a.level] - order[b.level]).map((item) =>
          <button key={item.id} type="button" className="flex items-start gap-2 rounded-control px-1.5 py-1.5 text-start hover:bg-hover" onClick={() => { close(); open(item.id); }}>
            <span aria-label={t(`automations.extras.level.${item.level}`)} className="h-[18px] shrink-0"><StatusDot status={levelStatus[item.level]} className="h-[18px]" /></span>
            <span className="min-w-0 flex-1"><span className="block text-[13px] font-medium leading-[18px]">{item.name}</span>{item.lines.map((line, index) => <span key={index} className="block text-muted">{line}</span>)}</span>
          </button>)}</div>}
      </>}
    </div>
  </Dialog>;
}

const MODES: readonly ReclaimMode[] = ["off", "report", "auto"];
/** Idle bots' rebuildable folders, from the page menu: the setting, the last report, Check now and Free now. */
export function StorageDialog({ close, ...props }: { close: () => void; snapshot: AutomationsSnapshot; view: CrewView; readOnly: boolean }) {
  const t = useT();
  return <Dialog title={t("automations.extras.storage")} onClose={close} className="w-[min(560px,calc(100vw-48px))]!"><StorageSection {...props} /></Dialog>;
}

function StorageSection({ snapshot, view, readOnly }: { snapshot: AutomationsSnapshot; view: CrewView; readOnly: boolean }) {
  const t = useT();
  const [busy, setBusy] = useState<"check" | "free" | null>(null);
  const [days, setDays] = useState(snapshot.settings.reclaimIdleDays);
  useEffect(() => setDays(snapshot.settings.reclaimIdleDays), [snapshot.settings.reclaimIdleDays]);
  const report = snapshot.reclaim;
  const total = report?.items.reduce((sum, item) => sum + item.bytes, 0) ?? 0;
  const run = (kind: "check" | "free") => { setBusy(kind); void act(() => api.reclaimNow(kind === "free")).catch((error) => view.report(problemText(error))).finally(() => setBusy(null)); };
  const save = (change: Parameters<typeof api.setSettings>[0]) => void act(() => api.setSettings(change)).catch((error) => view.report(problemText(error)));
  return <section aria-label={t("automations.extras.storage")} className="flex flex-col gap-1 text-xs">
    <div className="flex min-h-9 items-center justify-between gap-3 text-[13px]">
      <span className="min-w-0">{t("automations.extras.freeSpace")}</span>
      <Segmented label={t("automations.extras.freeSpace")} value={snapshot.settings.reclaim} options={MODES.map((value) => ({ value, label: t(`automations.extras.mode.${value}`) }))} onChange={(reclaim) => !readOnly && save({ reclaim })} />
    </div>
    <div className="flex min-h-9 items-center justify-between gap-3 text-[13px]">
      <label htmlFor="automations-idle-days" className="min-w-0">{t("automations.extras.idleAfter")}</label>
      <span className="flex items-center gap-2 text-muted">
        <input id="automations-idle-days" type="number" min={1} max={90} value={days} disabled={readOnly} aria-label={t("automations.extras.idleAfterDays")} onChange={(event) => setDays(Number(event.target.value))}
          onBlur={() => days !== snapshot.settings.reclaimIdleDays && save({ reclaimIdleDays: Math.max(1, Math.min(90, Math.round(days) || 1)) })}
          className={`${fieldClass} h-7! w-16!`} />{t("automations.extras.days")}
        <Button size="sm" disabled={readOnly || busy !== null} onClick={() => run("check")}>{t(busy === "check" ? "automations.extras.checking" : "automations.extras.checkNow")}</Button>
      </span>
    </div>
    {report && <div className="flex flex-col">
      <p className="mb-1 text-muted">{t("automations.panel.lastChecked", { time: formatInstant(report.at, snapshot.timeZone, snapshot.now) })}
        {` · ${report.freedBytes > 0 ? t("automations.extras.freed", { size: bytesText(report.freedBytes) }) : report.items.length ? t("automations.extras.canBeFreed", { size: bytesText(total) }) : t("automations.extras.nothingToFree")}`}
        {report.items.length > 0 && report.freedBytes === 0 && <> · <LinkButton tone="accent" disabled={readOnly || busy !== null} onClick={() => run("free")}>{t(busy === "free" ? "automations.extras.freeing" : "automations.extras.freeNow")}</LinkButton></>}</p>
      {report.items.slice(0, 20).map((item) => <div key={`${item.chat.id}:${item.path}`} className="flex gap-2 px-1.5 py-0.5">
        <span className="w-28 shrink-0 truncate text-muted">{chatName(view.roster, item.chat)}</span>
        <span className="min-w-0 flex-1 truncate font-mono text-meta" title={item.path}>{item.path}</span>
        <span className="shrink-0 text-muted">{item.kind} · {bytesText(item.bytes)}</span>
      </div>)}
    </div>}
  </section>;
}
