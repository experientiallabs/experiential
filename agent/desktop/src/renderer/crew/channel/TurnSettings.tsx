import { useEffect, useState } from "react";
import type { CrewSettings } from "../../../shared.js";
import { settingsSections } from "../slots/settings.js";
import { useCrewShell } from "../shell.js";
import { t as translate, useT } from "../locales/use-locale.js";

const MINUTES = /^\d{1,4}$/;

function MinutesField({ label, hint, value, save, max = 1440 }: { label: string; hint: string; value: number; save(minutes: number): Promise<void>; max?: number }) {
  const t = useT();
  const [text, setText] = useState(String(value));
  const [problem, setProblem] = useState("");
  useEffect(() => setText(String(value)), [value]);
  async function commit() {
    const minutes = Number(text);
    if (!MINUTES.test(text) || minutes < 1 || minutes > max) { setProblem(max === 1440 ? t("teams.turns.invalid") : t("rosterCross.minutesRange", { max })); return; }
    setProblem("");
    if (minutes !== value) await save(minutes).catch((error: Error) => setProblem(error.message));
  }
  return <label className="crew-field">{label}
    <span className="crew-field-hint">{hint}</span>
    <span className="flex items-center gap-2 font-normal">
      <input inputMode="numeric" className="w-24" value={text} aria-invalid={!!problem} onChange={(event) => setText(event.target.value)}
        onBlur={() => void commit()} onKeyDown={(event) => { if (event.key === "Enter") void commit(); }} />{t("teams.turns.minutesUnit")}</span>
    {problem && <span role="alert" className="text-xs font-normal text-danger">{problem}</span>}
  </label>;
}

/** Settings > Crew turns: when group and silent turns stop, and whether idle chats keep the cache warm. */
function TurnSettings() {
  const t = useT();
  const shell = useCrewShell();
  const settings = shell.crewSettings;
  if (!settings) return <p className="text-xs text-muted">{t("teams.turns.loading")}</p>;
  const save = async (change: Partial<Pick<CrewSettings, "groupTurnMinutes" | "stallMinutes" | "keepWarm" | "connectorCallMinutes">>) => {
    await window.desktop.crew.saveCrewSettings(change);
    await shell.refreshSettings();
  };
  return <div className="crew-fields !p-0">
    <MinutesField label={t("teams.turns.group")} hint={t("teams.turns.groupHint")} value={settings.groupTurnMinutes} save={(groupTurnMinutes) => save({ groupTurnMinutes })} />
    <MinutesField label={t("teams.turns.silent")} hint={t("teams.turns.silentHint")} value={settings.stallMinutes} save={(stallMinutes) => save({ stallMinutes })} />
    <MinutesField label={t("rosterCross.connectorCall")} hint={t("rosterCross.connectorCallHint")} max={60}
      value={settings.connectorCallMinutes} save={(connectorCallMinutes) => save({ connectorCallMinutes })} />
    <label className="flex items-center gap-2 text-[13px]"><input type="checkbox" checked={settings.keepWarm} onChange={(event) => void save({ keepWarm: event.target.checked })} />
      {t("teams.turns.keepWarm")}</label>
  </div>;
}

settingsSections.register({ id: "turns", order: 10, get label() { return translate("teams.turns.section"); }, render: () => <TurnSettings /> });

/** A conversation's own turn limit: the group default or 30, 60 or 120 minutes. A new choice applies to the next turn. */
export function TurnLimit({ conversationId }: { conversationId: string }) {
  const t = useT();
  const shell = useCrewShell();
  const current = shell.crewSettings?.turnLimits[conversationId] ?? null;
  const fallback = shell.crewSettings?.groupTurnMinutes ?? 5;
  return <label className="crew-field">{t("crew.profile.turnLimit")}
    <select value={current ?? ""} onChange={(event) => void shell.run(async () => {
      await window.desktop.crew.setTurnLimit(conversationId, event.target.value ? Number(event.target.value) : null);
      await shell.refreshSettings();
    })}>
      <option value="">{t("teams.turns.groupDefault", { count: fallback })}</option>
      {[30, 60, 120].map((minutes) => <option key={minutes} value={minutes}>{t("teams.turns.minutes", { count: minutes })}</option>)}
      {current !== null && ![30, 60, 120].includes(current) && <option value={current}>{t("teams.turns.minutes", { count: current })}</option>}
    </select>
    <span className="crew-field-hint">{t("teams.turns.nextTurn")}</span>
  </label>;
}
