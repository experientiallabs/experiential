/** The page's low-credit line (A-1024), health report (A-1135) and idle-folder storage section (A-1157..1159). */
import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { AutomationsSnapshot, HealthReport, ReclaimMode } from "../../../main/crew/automations/types.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import type { CrewView } from "../slots/types.js";
import { bytesText, chatName, dueSoon, problemText, type Entry } from "./logic.js";
import { act, api, showToast } from "./store.js";
import { LinkButton, Segmented } from "./ui.js";

/** Below this many credits, automations due today may stop. */
export const LOW_CREDITS = 100;

/** One line when credits are low and something is due within a day. */
export function LowCredits({ entries, now, readOnly }: { entries: Entry[]; now: number; readOnly: boolean }) {
  const [balance, setBalance] = useState<number | null>(null);
  useEffect(() => {
    let current = true;
    window.desktop.accountUsage().then((usage) => { if (current) setBalance(usage.balanceCredits); }, () => { if (current) setBalance(null); });
    return () => { current = false; };
  }, [entries.length]);
  const due = dueSoon(entries, now);
  if (balance === null || balance >= LOW_CREDITS || !due.length) return null;
  const ids = due.map((entry) => entry.id);
  return <p role="status" className="flex flex-wrap items-center gap-2 text-danger">Credits are low ({Math.max(0, Math.floor(balance))} left). Automations due today may stop.
    <LinkButton tone="accent" onClick={() => void window.desktop.openCredits().catch(() => {})}>Add credits</LinkButton>
    <LinkButton disabled={readOnly} onClick={() => void act(() => api.setAllEnabled(ids, false)).then(
      () => showToast(`Paused ${ids.length} due today`, () => act(() => api.setAllEnabled(ids, true))), (error) => showToast(problemText(error)))}>Pause due today</LinkButton>
  </p>;
}

const levelDot = { ok: "bg-accent", warning: "bg-muted", problem: "bg-danger" } as const;
export function HealthDialog({ close, open }: { close: () => void; open: (id: string) => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [report, setReport] = useState<HealthReport | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => { dialog.current?.showModal(); void api.health().then(setReport, (error) => setProblem(problemText(error))); }, []);
  const order = { problem: 0, warning: 1, ok: 2 } as const;
  return <dialog ref={dialog} className="crew-dialog w-[min(600px,calc(100%-48px))]!" aria-label="Health" onClose={close}>
    <header className="flex items-center gap-2 border-b border-line px-5 py-3.5"><h2 className="text-base font-semibold tracking-[-0.03em]">Health</h2>
      <button type="button" className="icon-button ml-auto" aria-label="Close" onClick={() => dialog.current?.close()}><X size={16} /></button></header>
    <div className="flex flex-col gap-4 px-5 py-4 text-xs">
      {problem ? <p role="alert" className="text-danger">{problem}</p> : !report ? <p className="text-muted">Checking...</p> : <>
        <div className="flex flex-col gap-1">{report.lines.map((line, index) => <p key={index} className={index ? "text-muted" : "font-medium"}>{line}</p>)}</div>
        {report.automations.length > 0 && <div className="flex flex-col">{[...report.automations].sort((a, b) => order[a.level] - order[b.level]).map((item) =>
          <button key={item.id} type="button" className="flex items-start gap-2 rounded-md px-1.5 py-1.5 text-left hover:bg-hover" onClick={() => { dialog.current?.close(); open(item.id); }}>
            <span aria-label={item.level} className={`mt-[5px] size-2 shrink-0 rounded-full ${levelDot[item.level]}`} />
            <span className="min-w-0 flex-1"><span className="block font-medium">{item.name}</span>{item.lines.map((line, index) => <span key={index} className="block text-muted">{line}</span>)}</span>
          </button>)}</div>}
      </>}
    </div>
  </dialog>;
}

const MODES: { value: ReclaimMode; label: string }[] = [{ value: "off", label: "Off" }, { value: "report", label: "Report" }, { value: "auto", label: "Automatically" }];
/** Idle bots' rebuildable folders: the setting, the last report, Check now and Free now. */
export function StorageSection({ snapshot, view, readOnly }: { snapshot: AutomationsSnapshot; view: CrewView; readOnly: boolean }) {
  const [busy, setBusy] = useState<"check" | "free" | null>(null);
  const [days, setDays] = useState(snapshot.settings.reclaimIdleDays);
  useEffect(() => setDays(snapshot.settings.reclaimIdleDays), [snapshot.settings.reclaimIdleDays]);
  const report = snapshot.reclaim;
  const total = report?.items.reduce((sum, item) => sum + item.bytes, 0) ?? 0;
  const run = (kind: "check" | "free") => { setBusy(kind); void act(() => api.reclaimNow(kind === "free")).catch((error) => view.report(problemText(error))).finally(() => setBusy(null)); };
  const save = (change: Parameters<typeof api.setSettings>[0]) => void act(() => api.setSettings(change)).catch((error) => view.report(problemText(error)));
  return <section aria-label="Storage" className="mt-8 flex flex-col gap-2 border-t border-line pt-4 text-xs">
    <h3 className="font-semibold text-muted">Storage</h3>
    <div className="flex flex-wrap items-center gap-3">
      <span>Free space in idle bots' folders</span>
      <Segmented label="Free space in idle bots' folders" value={snapshot.settings.reclaim} options={MODES} onChange={(reclaim) => !readOnly && save({ reclaim })} />
      <label className="flex items-center gap-1.5 text-muted">Idle after
        <input type="number" min={1} max={90} value={days} disabled={readOnly} aria-label="Idle after days" onChange={(event) => setDays(Number(event.target.value))}
          onBlur={() => days !== snapshot.settings.reclaimIdleDays && save({ reclaimIdleDays: Math.max(1, Math.min(90, Math.round(days) || 1)) })}
          className="h-7 w-14 rounded-md border border-line-strong bg-surface px-2 text-ink" />days</label>
      <LinkButton disabled={readOnly || busy !== null} onClick={() => run("check")}>{busy === "check" ? "Checking..." : "Check now"}</LinkButton>
    </div>
    {report && <div className="flex flex-col">
      <p className="mb-1 text-muted">Last checked {formatInstant(report.at, snapshot.timeZone, snapshot.now)}
        {report.freedBytes > 0 ? ` · freed ${bytesText(report.freedBytes)}` : report.items.length ? ` · ${bytesText(total)} can be freed` : " · nothing to free"}
        {report.items.length > 0 && report.freedBytes === 0 && <> · <LinkButton tone="accent" disabled={readOnly || busy !== null} onClick={() => run("free")}>{busy === "free" ? "Freeing..." : "Free now"}</LinkButton></>}</p>
      {report.items.slice(0, 20).map((item) => <div key={`${item.chat.id}:${item.path}`} className="flex gap-2 px-1.5 py-0.5">
        <span className="w-28 shrink-0 truncate text-muted">{chatName(view.roster, item.chat)}</span>
        <span className="min-w-0 flex-1 truncate font-mono text-[11px]" title={item.path}>{item.path}</span>
        <span className="shrink-0 text-muted">{item.kind} · {bytesText(item.bytes)}</span>
      </div>)}
    </div>}
  </section>;
}
