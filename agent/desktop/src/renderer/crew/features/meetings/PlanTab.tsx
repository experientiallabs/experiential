import { useCallback, useEffect, useRef, useState } from "react";
import type { PlanDocument } from "../../../../main/crew-features/meetings-plan.js";
import { Markdown } from "../../../components/Markdown.js";
import { Button } from "../../../ui/index.js";
import { useCrewFeatureEvent } from "../../view.js";
import { meetingsApi, message } from "./state.js";
import { currentLocale, useT } from "../../locales/use-locale.js";

const day = (iso: string) => new Date(iso).toLocaleDateString(currentLocale(), { month: "short", day: "numeric" });
const full = (iso: string) => new Date(iso).toLocaleString(currentLocale(), { month: "short", day: "numeric", year: "numeric", hour: "numeric", minute: "2-digit" });

/** A channel's shared plan: the current version, editing it, and its history with restore. */
export function PlanTab({ channelId }: { channelId: string }) {
  const [plan, setPlan] = useState<PlanDocument | null>(null);
  const [editing, setEditing] = useState(false);
  const [history, setHistory] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const draft = useRef<HTMLTextAreaElement>(null);
  const t = useT();
  const load = useCallback(() => {
    void meetingsApi.planRead(channelId).then(setPlan, (error) => setProblem(message(error)));
  }, [channelId]);
  useEffect(load, [load]);
  useCrewFeatureEvent("meetings", "plan", (payload) => { if ((payload as { channelId?: string } | null)?.channelId === channelId) load(); });
  useEffect(() => { if (editing) draft.current?.focus(); }, [editing]);
  const current = plan?.versions.at(-1) ?? null;
  const earlier = plan ? plan.versions.filter((version) => version !== current).reverse() : [];
  const save = () => {
    void meetingsApi.planWrite(channelId, draft.current?.value ?? "", current?.version ?? 0)
      .then((next) => { setPlan(next); setEditing(false); setProblem(null); }, (error) => setProblem(message(error)));
  };
  const restore = (version: number) => {
    void meetingsApi.planRestore(channelId, version).then((next) => { setPlan(next); setProblem(null); }, (error) => setProblem(message(error)));
  };
  if (!plan) return <p className="meetings-meta">{problem ?? t("voice.common.loading")}</p>;
  return <div className="meetings-plan" aria-label={t("voice.meetings.plan")}>
    {/* Before the first version the empty line carries the one action (round 6 P-R8); the bar is for a plan that exists. */}
    {!editing && current && <div className="meetings-plan-bar">
      <span className="meetings-plan-version" title={`${current.by} · ${full(current.savedAt)}`}>{`v${current.version} · ${day(current.savedAt)}`}</span>
      <span className="ms-auto flex gap-1">
        {earlier.length > 0 && <Button size="sm" aria-expanded={history} onClick={() => setHistory(!history)}>{t("voice.meetings.history")}</Button>}
        <Button size="sm" onClick={() => setEditing(true)}>{t("common.edit")}</Button>
      </span>
    </div>}
    {problem && <p role="alert" className="meetings-plan-problem">{problem}</p>}
    {editing
      ? <div className="meetings-plan-editor">
        <textarea ref={draft} aria-label={t("voice.meetings.plan")} defaultValue={current?.text ?? ""} spellCheck
          onKeyDown={(event) => {
            if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setEditing(false); }
            if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); save(); }
          }} />
        <span className="flex justify-end gap-2"><Button size="sm" onClick={() => setEditing(false)}>{t("common.cancel")}</Button><Button size="sm" variant="primary" onClick={save}>{t("common.save")}</Button></span>
      </div>
      : current?.text.trim() ? <div className="meetings-plan-text"><Markdown content={current.text} /></div>
      : <p className="meetings-meta">{t("knowledge.meetings.planEmpty")}{!current && <>{" "}<button type="button" className="crew-bp-inline-link" onClick={() => setEditing(true)}>{t("knowledge.meetings.planWrite")}</button></>}</p>}
    {history && !editing && <ol className="meetings-plan-history" aria-label={t("voice.meetings.planHistory")}>
      {earlier.map((version) => <li key={version.version}>
        <span className="meetings-plan-version" title={`${version.by} · ${full(version.savedAt)}`}>
          <strong>v{version.version}</strong>{` · ${day(version.savedAt)}`}{version.restoredFrom ? ` · ${t("voice.meetings.fromVersion", { version: version.restoredFrom })}` : ""}</span>
        <Button size="sm" onClick={() => restore(version.version)}>{t("voice.meetings.restore")}</Button>
      </li>)}
    </ol>}
  </div>;
}
