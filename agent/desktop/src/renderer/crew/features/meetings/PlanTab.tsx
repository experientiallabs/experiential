import { useCallback, useEffect, useRef, useState } from "react";
import type { PlanDocument } from "../../../../main/crew-features/meetings-plan.js";
import { Markdown } from "../../../components/Markdown.js";
import { useCrewFeatureEvent } from "../../view.js";
import { meetingsApi, message } from "./state.js";

const when = (iso: string) => new Date(iso).toLocaleString("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

/** A channel's shared plan: the current version, editing it, and its history with restore. */
export function PlanTab({ channelId }: { channelId: string }) {
  const [plan, setPlan] = useState<PlanDocument | null>(null);
  const [editing, setEditing] = useState(false);
  const [history, setHistory] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const draft = useRef<HTMLTextAreaElement>(null);
  const load = useCallback(() => {
    void meetingsApi.planRead(channelId).then(setPlan, (error) => setProblem(message(error)));
  }, [channelId]);
  useEffect(load, [load]);
  useCrewFeatureEvent("meetings", "plan", (payload) => { if ((payload as { channelId?: string } | null)?.channelId === channelId) load(); });
  useEffect(() => { if (editing) draft.current?.focus(); }, [editing]);
  const current = plan?.versions.at(-1) ?? null;
  const save = () => {
    void meetingsApi.planWrite(channelId, draft.current?.value ?? "", current?.version ?? 0)
      .then((next) => { setPlan(next); setEditing(false); setProblem(null); }, (error) => setProblem(message(error)));
  };
  const restore = (version: number) => {
    void meetingsApi.planRestore(channelId, version).then((next) => { setPlan(next); setProblem(null); }, (error) => setProblem(message(error)));
  };
  if (!plan) return <p className="meetings-meta">{problem ?? "Loading..."}</p>;
  return <div className="meetings-plan" aria-label="Plan">
    <div className="meetings-plan-bar">
      <span className="meetings-meta">{current ? `Version ${current.version} · ${current.by} · ${when(current.savedAt)}` : "No plan yet"}</span>
      {!editing && <span className="ml-auto flex gap-1">
        {plan.versions.length > 1 && <button type="button" className="button" aria-expanded={history} onClick={() => setHistory(!history)}>History</button>}
        <button type="button" className="button" onClick={() => setEditing(true)}>{current ? "Edit" : "Write"}</button>
      </span>}
    </div>
    {problem && <p role="alert" className="meetings-plan-problem">{problem}</p>}
    {editing
      ? <div className="meetings-plan-editor">
        <textarea ref={draft} aria-label="Plan" defaultValue={current?.text ?? ""} spellCheck
          onKeyDown={(event) => {
            if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setEditing(false); }
            if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); save(); }
          }} />
        <span className="flex justify-end gap-1"><button type="button" className="button" onClick={() => setEditing(false)}>Cancel</button><button type="button" className="button" data-primary="" onClick={save}>Save</button></span>
      </div>
      : current?.text.trim() ? <div className="meetings-plan-text"><Markdown content={current.text} /></div>
      : <p className="meetings-meta">The channel's bots read and update this page with the room_plan tool.</p>}
    {history && !editing && <ol className="meetings-plan-history" aria-label="Plan history">
      {[...plan.versions].reverse().map((version) => <li key={version.version}>
        <span><strong>v{version.version}</strong> {version.by} · {when(version.savedAt)}{version.restoredFrom ? ` · from v${version.restoredFrom}` : ""}</span>
        {version !== current && <button type="button" className="button" onClick={() => restore(version.version)}>Restore</button>}
      </li>)}
    </ol>}
  </div>;
}
