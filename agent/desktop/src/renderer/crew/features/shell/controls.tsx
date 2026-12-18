import { useEffect, useId, useState, type ReactNode } from "react";
import { SettingsRow } from "../../../components/SettingsSections.js";
import type { CapPeriod, SpendCap } from "../../../../main/crew-features/shell/settings.js";
import { useT } from "../../locales/use-locale.js";

/** A settings row with an on/off switch. */
export function SwitchRow({ title, description, checked, disabled, onChange }: {
  title: string; description?: ReactNode; checked: boolean; disabled?: boolean; onChange: (value: boolean) => void;
}) {
  const id = useId();
  // The switch moves at once; the saved value replaces it when the host answers.
  const [shown, setShown] = useState(checked);
  useEffect(() => setShown(checked), [checked]);
  return <SettingsRow title={<label htmlFor={id}>{title}</label>} description={description}>
    <input id={id} type="checkbox" role="switch" className="browser-access-switch" checked={shown} disabled={disabled} onChange={(event) => { setShown(event.target.checked); onChange(event.target.checked); }} />
  </SettingsRow>;
}

/** A native select styled like the app's other controls. */
export function Select<T extends string>({ label, value, options, onChange, disabled }: {
  label: string; value: T; options: ReadonlyArray<{ value: T; label: string }>; onChange: (value: T) => void; disabled?: boolean;
}) {
  return <select aria-label={label} className="crew-shell-select" value={value} disabled={disabled} onChange={(event) => onChange(event.target.value as T)}>
    {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
  </select>;
}

/** Edits a spend cap: credits and a window, or none. Saves on Set; Remove clears it. */
export function CapEditor({ label, cap, save }: { label: string; cap: SpendCap | null; save: (cap: SpendCap | null) => Promise<void> }) {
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
    <input aria-label={t("cap.credits")} inputMode="decimal" placeholder={t("cap.none")} value={credits} onChange={(event) => setCredits(event.target.value)} />
    <Select label={t("cap.period")} value={period} onChange={setPeriod} options={[
      { value: "day", label: t("cap.perDay") }, { value: "month", label: t("cap.perMonth") }, { value: "total", label: t("cap.allTime") },
    ]} />
    {changed && <button type="submit" className="button" disabled={saving}>{t("cap.set")}</button>}
    {cap && !changed && <button type="button" className="button" disabled={saving} onClick={() => void run(null)}>{t("cap.remove")}</button>}
    {problem && <span role="alert" className="crew-cap-problem">{problem}</span>}
  </form>;
}

/** A thin bar for a cap: filled to the share used, amber from 80%, red when reached. */
export function CapBar({ ratio, label }: { ratio: number; label: string }) {
  const state = ratio >= 1 ? "reached" : ratio >= 0.8 ? "near" : "ok";
  return <span className="crew-cap-bar" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(ratio * 100)} data-state={state}>
    <i style={{ width: `${Math.max(2, Math.round(ratio * 100))}%` }} />
  </span>;
}
