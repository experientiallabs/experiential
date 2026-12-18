import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import type { BackupApi, CleanupResult, LogCleanup, StorageUsage } from "../../../../main/crew-features/backup.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { messageOf } from "../share/ShareDialog.js";
import { bytes } from "./format.js";

const api = crewFeature<BackupApi>("backup");
const ago = (at: number) => {
  const minutes = Math.round((Date.now() - at) / 60_000);
  return minutes < 1 ? "just now" : minutes < 60 ? `${minutes} min ago` : new Date(at).toLocaleTimeString(undefined, { timeStyle: "short" });
};

/** One cleanup limit: a switch and its number, saved when either changes. */
function Limit({ label, unit, value, fallback, min, max, step, change }: {
  label: string; unit: string; value: number | null; fallback: number; min: number; max: number; step: number; change: (value: number | null) => void;
}) {
  const [draft, setDraft] = useState(String(value ?? fallback));
  useEffect(() => setDraft(String(value ?? fallback)), [value]);
  const commit = () => {
    const number = Number(draft);
    if (Number.isFinite(number) && number >= min && number <= max) change(number);
    else setDraft(String(value ?? fallback));
  };
  return <div className="settings-row">
    <label className="storage-limit">
      <input type="checkbox" role="switch" className="browser-access-switch flex-none" aria-label={label} checked={value !== null} onChange={(event) => change(event.target.checked ? Number(draft) || fallback : null)} />
      <span className="settings-row-title">{label}</span>
    </label>
    <div className="settings-row-control">
      <input className="storage-number" type="number" inputMode="decimal" aria-label={`${label}, ${unit}`} min={min} max={max} step={step} value={draft} disabled={value === null}
        onChange={(event) => setDraft(event.target.value)} onBlur={commit} onKeyDown={(event) => { if (event.key === "Enter") commit(); }} />
      <span className="text-xs text-muted">{unit}</span>
    </div>
  </div>;
}

/** Settings → Storage: what Crew's folders use, per bot and channel, and the event log cleanup. */
export function StorageSettings() {
  const [usage, setUsage] = useState<StorageUsage | null>(null);
  const [measuring, setMeasuring] = useState(false);
  const [cleanup, setCleanup] = useState<LogCleanup | null>(null);
  const [cleaned, setCleaned] = useState<CleanupResult | null>(null);
  const [problem, setProblem] = useState("");
  const measure = () => {
    setMeasuring(true);
    void api.usage().then(setUsage, (error) => setProblem(messageOf(error))).finally(() => setMeasuring(false));
  };
  useEffect(() => { measure(); void api.cleanup().then(setCleanup, (error) => setProblem(messageOf(error))); }, []);
  useCrewFeatureEvent("backup", "cleaned", () => measure());
  const save = (next: LogCleanup) => { setProblem(""); void api.setCleanup(next).then(setCleanup, (error) => setProblem(messageOf(error))); };
  const total = usage ? usage.history + usage.files + usage.other : 0;
  const parts = usage ? [
    { label: "Conversations and skills", value: usage.history - usage.logs, tone: "a" },
    { label: "Run event logs", value: usage.logs, tone: "b" },
    { label: "Files in bots' folders", value: usage.files, tone: "c" },
    { label: "Settings and app skills", value: usage.other, tone: "d" },
  ] : [];
  return <div className="flex flex-col gap-8">
    <section className="settings-group" aria-label="Space used">
      <div className="storage-heading">
        <h4>Space used</h4>
        <button type="button" className="storage-measure" disabled={measuring} onClick={measure}><RefreshCw size={13} aria-hidden="true" />{measuring ? "Measuring…" : "Measure again"}</button>
      </div>
      {usage && <>
        <p className="storage-total"><strong>{bytes(total)}</strong> used by Crew</p>
        <div className="storage-bar" aria-hidden="true">{parts.map((part) => <span key={part.tone} data-tone={part.tone} style={{ flexGrow: Math.max(part.value, 0) }} />)}</div>
        <div className="settings-card">
          {parts.map((part) => <div className="storage-line" key={part.tone}><i data-tone={part.tone} aria-hidden="true" /><span>{part.label}</span><span className="settings-value">{bytes(Math.max(part.value, 0))}</span></div>)}
        </div>
        <p className="mt-2 text-xs text-muted">Measured {ago(usage.measuredAt)}. Project folders a channel works in are not counted.</p>
      </>}
    </section>
    {usage && usage.chats.length > 0 && <section className="settings-group" aria-label="What uses the space">
      <h4>What uses the space</h4>
      <div className="settings-card">
        {usage.chats.map((chat) => <div className="storage-line" key={chat.id}>
          <span className="storage-chat">{chat.kind === "channel" ? `#${chat.name}` : chat.name}</span>
          <span className="storage-detail">{chat.files ? `${bytes(chat.files)} of files` : ""}</span>
          <span className="settings-value">{bytes(chat.history + chat.files)}</span>
        </div>)}
      </div>
    </section>}
    {cleanup && <section className="settings-group" aria-label="Event log cleanup">
      <h4>Event log cleanup</h4>
      <div className="settings-card">
        <Limit label="Delete event logs of finished runs after" unit="days" value={cleanup.deleteAfterDays} fallback={90} min={1} max={3650} step={1}
          change={(days) => save({ ...cleanup, deleteAfterDays: days === null ? null : Math.round(days) })} />
        <Limit label="Trim each event log to" unit="MiB" value={cleanup.trimMiB} fallback={64} min={0.25} max={4096} step={0.25}
          change={(mib) => save({ ...cleanup, trimMiB: mib })} />
        <div className="settings-row">
          <div className="settings-row-copy"><p>Older turns then show less in the chat. Bots keep their memory of the conversation, and the newest turn, unread or working chats are never touched.</p></div>
          <div className="settings-row-control"><button type="button" className="button" disabled={cleanup.deleteAfterDays === null && cleanup.trimMiB === null}
            onClick={() => void api.cleanNow().then((result) => { setCleaned(result); measure(); }, (error) => setProblem(messageOf(error)))}>Clean up now</button></div>
        </div>
      </div>
      {cleaned && <p role="status" className="mt-2 text-xs text-muted">{cleaned.removed + cleaned.trimmed ? `Removed ${cleaned.removed} and trimmed ${cleaned.trimmed} event logs, ${bytes(cleaned.freed)} freed.` : "Nothing to clean up."}</p>}
    </section>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
