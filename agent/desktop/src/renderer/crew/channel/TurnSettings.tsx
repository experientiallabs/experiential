import { useEffect, useState } from "react";
import type { CrewSettings } from "../../../shared.js";
import { settingsSections } from "../slots/settings.js";
import { useCrewShell } from "../shell.js";
import { useT } from "../locales/use-locale.js";

const MINUTES = /^\d{1,4}$/;

function MinutesField({ label, hint, value, save, max = 1440 }: { label: string; hint: string; value: number; save(minutes: number): Promise<void>; max?: number }) {
  const [text, setText] = useState(String(value));
  const [problem, setProblem] = useState("");
  useEffect(() => setText(String(value)), [value]);
  async function commit() {
    const minutes = Number(text);
    if (!MINUTES.test(text) || minutes < 1 || minutes > max) { setProblem(`Enter a whole number from 1 to ${max.toLocaleString("en-US")}.`); return; }
    setProblem("");
    if (minutes !== value) await save(minutes).catch((error: Error) => setProblem(error.message));
  }
  return <label className="crew-field">{label}
    <span className="crew-field-hint">{hint}</span>
    <span className="flex items-center gap-2 font-normal">
      <input inputMode="numeric" className="w-24" value={text} aria-invalid={!!problem} onChange={(event) => setText(event.target.value)}
        onBlur={() => void commit()} onKeyDown={(event) => { if (event.key === "Enter") void commit(); }} />minutes</span>
    {problem && <span role="alert" className="text-xs font-normal text-danger">{problem}</span>}
  </label>;
}

/** Settings > Crew turns: when group and silent turns stop, and whether idle chats keep the cache warm. */
function TurnSettings() {
  const shell = useCrewShell();
  const t = useT();
  const settings = shell.crewSettings;
  if (!settings) return <p className="text-xs text-muted">Loading...</p>;
  const save = async (change: Partial<Pick<CrewSettings, "groupTurnMinutes" | "stallMinutes" | "keepWarm" | "connectorCallMinutes">>) => {
    await window.desktop.crew.saveCrewSettings(change);
    await shell.refreshSettings();
  };
  return <div className="crew-fields !p-0">
    <MinutesField label="Stop a group turn after" hint="A channel turn stops when no bot makes progress for this long." value={settings.groupTurnMinutes} save={(groupTurnMinutes) => save({ groupTurnMinutes })} />
    <MinutesField label="Stop a silent turn after" hint="Any turn that stays silent this long is stopped. A running tool may take up to two hours." value={settings.stallMinutes} save={(stallMinutes) => save({ stallMinutes })} />
    <MinutesField label={t("rosterCross.connectorCall")} hint={t("rosterCross.connectorCallHint")} max={60}
      value={settings.connectorCallMinutes} save={(connectorCallMinutes) => save({ connectorCallMinutes })} />
    <label className="flex items-center gap-2 text-[13px]"><input type="checkbox" checked={settings.keepWarm} onChange={(event) => void save({ keepWarm: event.target.checked })} />
      Keep the prompt cache warm on idle chats with a big context</label>
  </div>;
}

settingsSections.register({ id: "turns", order: 10, label: "Crew turns", render: () => <TurnSettings /> });

/** A conversation's own turn limit: the group default or 30, 60 or 120 minutes. A new choice applies to the next turn. */
export function TurnLimit({ conversationId }: { conversationId: string }) {
  const shell = useCrewShell();
  const current = shell.crewSettings?.turnLimits[conversationId] ?? null;
  const fallback = shell.crewSettings?.groupTurnMinutes ?? 5;
  return <label className="crew-field">Turn limit
    <select value={current ?? ""} onChange={(event) => void shell.run(async () => {
      await window.desktop.crew.setTurnLimit(conversationId, event.target.value ? Number(event.target.value) : null);
      await shell.refreshSettings();
    })}>
      <option value="">Group default ({fallback} min)</option>
      {[30, 60, 120].map((minutes) => <option key={minutes} value={minutes}>{minutes} minutes</option>)}
      {current !== null && ![30, 60, 120].includes(current) && <option value={current}>{current} minutes</option>}
    </select>
    <span className="crew-field-hint">A new choice applies to the next turn.</span>
  </label>;
}
