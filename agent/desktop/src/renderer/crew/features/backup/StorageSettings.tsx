import { useEffect, useId, useState } from "react";
import { Button, SettingsRow, SettingsSection, Switch } from "../../../ui/index.js";
import { RefreshCw } from "lucide-react";
import type { BackupApi, CleanupResult, LogCleanup, StorageUsage } from "../../../../main/crew-features/backup.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { messageOf } from "../share/ShareDialog.js";
import { bytes } from "./format.js";
import type { AttachmentUse } from "../../../../crew-chat-types.js";
import { chatApi } from "../../chat/useConversation.js";
import { t, useT } from "../../locales/use-locale.js";

const api = crewFeature<BackupApi>("backup");
const ago = (at: number) => {
  const minutes = Math.round((Date.now() - at) / 60_000);
  return minutes < 1 ? t("sharing.time.justNow") : minutes < 60 ? t("sharing.time.minutes", { count: minutes }) : new Date(at).toLocaleTimeString(undefined, { timeStyle: "short" });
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
  const id = useId();
  return <SettingsRow title={label} controlId={id}>
    {value !== null && <>
      <input className="storage-number" type="number" inputMode="decimal" aria-label={`${label}, ${unit}`} min={min} max={max} step={step} value={draft}
        onChange={(event) => setDraft(event.target.value)} onBlur={commit} onKeyDown={(event) => { if (event.key === "Enter") commit(); }} />
      <span className="text-xs text-muted">{unit}</span>
    </>}
    <Switch id={id} label={label} checked={value !== null} onChange={(event) => change(event.target.checked ? Number(draft) || fallback : null)} />
  </SettingsRow>;
}

/** Settings → Storage: what Crew's folders use, per bot and channel, and the event log cleanup. */
export function StorageSettings() {
  const t = useT();
  const [usage, setUsage] = useState<StorageUsage | null>(null);
  const [measuring, setMeasuring] = useState(false);
  const [cleanup, setCleanup] = useState<LogCleanup | null>(null);
  const [cleaned, setCleaned] = useState<CleanupResult | null>(null);
  const [problem, setProblem] = useState("");
  const [attached, setAttached] = useState<AttachmentUse | null>(null);
  const measure = () => {
    setMeasuring(true);
    void chatApi.attachmentStorage().then(setAttached, () => setAttached(null));
    void api.usage().then(setUsage, (error) => setProblem(messageOf(error))).finally(() => setMeasuring(false));
  };
  useEffect(() => { measure(); void api.cleanup().then(setCleanup, (error) => setProblem(messageOf(error))); }, []);
  useCrewFeatureEvent("backup", "cleaned", () => measure());
  const save = (next: LogCleanup) => { setProblem(""); void api.setCleanup(next).then(setCleanup, (error) => setProblem(messageOf(error))); };
  const total = usage ? usage.history + usage.files + usage.other : 0;
  const parts = usage ? [
    { label: t("sharing.storage.history"), value: usage.history - usage.logs, tone: "a" },
    { label: t("sharing.storage.logs"), value: usage.logs, tone: "b" },
    { label: t("sharing.storage.files"), value: usage.files, tone: "c" },
    { label: t("sharing.storage.other"), value: usage.other, tone: "d" },
  ] : [];
  // The total sits inside the sentence wherever the language puts it.
  const [totalBefore, totalAfter = ""] = t("sharing.storage.total").split("{size}");
  return <div className="flex flex-col gap-8">
    <section className="settings-group" aria-label={t("sharing.storage.used")}>
      <div className="storage-heading">
        <h4>{t("sharing.storage.used")}</h4>
        <Button size="sm" variant="ghost" disabled={measuring} icon={<RefreshCw size={13} />} onClick={measure}>{measuring ? t("sharing.storage.measuring") : t("sharing.storage.measure")}</Button>
      </div>
      {usage && <>
        <p className="storage-total">{totalBefore}<strong>{bytes(total)}</strong>{totalAfter}</p>
        <div className="storage-bar" aria-hidden="true">{parts.map((part) => <span key={part.tone} data-tone={part.tone} style={{ flexGrow: Math.max(part.value, 0) }} />)}</div>
        <div className="settings-card">
          {parts.map((part) => <div className="storage-line" key={part.tone}><i data-tone={part.tone} aria-hidden="true" /><span>{part.label}</span><span className="settings-value">{bytes(Math.max(part.value, 0))}</span></div>)}
        </div>
        {attached && <p className="mt-2 text-xs text-muted" aria-label={t("chat.storage.attachmentsLabel")}>{t("chat.storage.attachments", { size: bytes(attached.bytes + attached.deliveredBytes), count: attached.files + attached.deliveredFiles })}</p>}
        <p className="mt-2 text-xs text-muted">{t("sharing.storage.measured", { when: ago(usage.measuredAt) })}</p>
      </>}
    </section>
    {usage && usage.chats.length > 0 && <SettingsSection title={t("sharing.storage.what")}>
        {usage.chats.map((chat) => <div className="storage-line" key={chat.id}>
          <span className="storage-chat">{chat.kind === "channel" ? `#${chat.name}` : chat.name}</span>
          <span className="storage-detail">{chat.files ? t("sharing.storage.ofFiles", { size: bytes(chat.files) }) : ""}</span>
          <span className="settings-value">{bytes(chat.history + chat.files)}</span>
        </div>)}
    </SettingsSection>}
    {cleanup && <div className="flex flex-col gap-2"><SettingsSection title={t("sharing.storage.cleanup")}>
        <Limit label={t("sharing.storage.deleteAfter")} unit={t("sharing.storage.days")} value={cleanup.deleteAfterDays} fallback={90} min={1} max={3650} step={1}
          change={(days) => save({ ...cleanup, deleteAfterDays: days === null ? null : Math.round(days) })} />
        <Limit label={t("sharing.storage.trim")} unit={t("sharing.storage.mib")} value={cleanup.trimMiB} fallback={64} min={0.25} max={4096} step={0.25}
          change={(mib) => save({ ...cleanup, trimMiB: mib })} />
        <SettingsRow title={t("sharing.storage.cleanNow")} description={t("sharing.storage.cleanupLine")}>
          {(cleanup.deleteAfterDays !== null || cleanup.trimMiB !== null) && <Button
            onClick={() => void api.cleanNow().then((result) => { setCleaned(result); measure(); }, (error) => setProblem(messageOf(error)))}>{t("sharing.storage.clean")}</Button>}
        </SettingsRow>
      </SettingsSection>
      {cleaned && <p role="status" className="text-xs text-muted">{cleaned.removed + cleaned.trimmed ? t("sharing.storage.cleaned", { removed: cleaned.removed, trimmed: cleaned.trimmed, size: bytes(cleaned.freed) }) : t("sharing.storage.nothing")}</p>}
    </div>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
