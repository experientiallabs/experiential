import { useEffect, useId, useState, type ReactNode } from "react";
import { Button, Select as UiSelect, SettingsRow, Switch } from "../../../ui/index.js";
import type { CapPeriod, SpendCap } from "../../../../main/crew-features/shell/settings.js";
import { useT } from "../../locales/use-locale.js";
import { formatCredits } from "./api.js";

/** A settings row with an on/off switch. */
export function SwitchRow({ title, description, checked, disabled, onChange }: {
  title: string; description?: ReactNode; checked: boolean; disabled?: boolean; onChange: (value: boolean) => void;
}) {
  const id = useId();
  // The switch moves at once; the saved value replaces it when the host answers.
  const [shown, setShown] = useState(checked);
  useEffect(() => setShown(checked), [checked]);
  return <SettingsRow title={title} description={description} controlId={id}>
    <Switch id={id} checked={shown} disabled={disabled} onChange={(event) => { setShown(event.target.checked); onChange(event.target.checked); }} />
  </SettingsRow>;
}

/** A choice from a short list: the ui layer's Select (the shared menu, never the OS popup). */
export function Select<T extends string>({ label, value, options, onChange, disabled, id }: {
  label: string; value: T; options: ReadonlyArray<{ value: T; label: string }>; onChange: (value: T) => void; disabled?: boolean; id?: string;
}) {
  return <UiSelect id={id} label={label} value={value} options={options} disabled={disabled} onChange={onChange} className="crew-shell-select" />;
}

/** Edits a spend cap: credits and a window, or none. Saves on Set; Remove clears it. */
export function CapEditor({ label, cap, save, autoFocus }: { label: string; cap: SpendCap | null; save: (cap: SpendCap | null) => Promise<void>; autoFocus?: boolean }) {
  const t = useT();
  const [credits, setCredits] = useState(cap ? String(cap.credits) : "");
  const [period, setPeriod] = useState<CapPeriod>(cap?.period ?? "month");
  const [problem, setProblem] = useState("");
  const [saving, setSaving] = useState(false);
  const value = Number(credits.replace(",", "."));
  const changed = !cap ? credits.trim() !== "" : String(cap.credits) !== credits || cap.period !== period;
  async function run(next: SpendCap | null) {
    setSaving(true); setProblem("");
    try { await save(next); if (!next) setCredits(""); }
    catch (error) { setProblem((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); }
    finally { setSaving(false); }
  }
  return <form className="crew-cap" aria-label={label} onSubmit={(event) => { event.preventDefault(); if (Number.isFinite(value) && value > 0) void run({ credits: value, period }); else setProblem(t("cap.invalid")); }}>
    <span className="crew-cap-controls">
      <input aria-label={t("cap.credits")} autoFocus={autoFocus} inputMode="decimal" placeholder={t("cap.none")} value={credits} onChange={(event) => setCredits(event.target.value)} />
      <Select label={t("cap.period")} value={period} onChange={setPeriod} options={[
        { value: "day", label: t("cap.perDay") }, { value: "month", label: t("cap.perMonth") }, { value: "total", label: t("cap.allTime") },
      ]} />
      {changed && <Button type="submit" disabled={saving}>{t("cap.set")}</Button>}
      {cap && !changed && <Button disabled={saving} onClick={() => void run(null)}>{t("cap.remove")}</Button>}
    </span>
    {problem && <span role="alert" className="crew-cap-problem">{problem}</span>}
  </form>;
}

/** A cap as words ("No cap", "500 credits per month") with an Edit action; Edit shows the editor in its place. */
export function CapSummary({ label, cap, save }: { label: string; cap: SpendCap | null; save: (cap: SpendCap | null) => Promise<void> }) {
  const t = useT();
  const [editing, setEditing] = useState(false);
  const period = { day: t("cap.perDay"), month: t("cap.perMonth"), total: t("cap.allTime") };
  if (editing) return <span className="crew-cap-editing">
    <CapEditor autoFocus label={label} cap={cap} save={async (next) => { await save(next); setEditing(false); }} />
    <Button variant="ghost" onClick={() => setEditing(false)}>{t("common.cancel")}</Button>
  </span>;
  return <span className="crew-cap-summary">
    <span className="settings-value">{cap ? `${formatCredits(cap.credits)} ${period[cap.period]}` : t("cap.none")}</span>
    <Button size="sm" variant="ghost" className="crew-cap-edit" aria-label={`${t("common.edit")}: ${label}`} onClick={() => setEditing(true)}>{t("common.edit")}</Button>
  </span>;
}

/** A thin bar for a cap: filled to the share used, amber from 80%, red when reached. */
export function CapBar({ ratio, label }: { ratio: number; label: string }) {
  const state = ratio >= 1 ? "reached" : ratio >= 0.8 ? "near" : "ok";
  return <span className="crew-cap-bar" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(ratio * 100)} data-state={state}>
    <i style={{ width: `${Math.max(2, Math.round(ratio * 100))}%` }} />
  </span>;
}
