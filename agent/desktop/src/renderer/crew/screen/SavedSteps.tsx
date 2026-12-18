import { useEffect, useState } from "react";
import { Play, Trash2 } from "lucide-react";
import type { SavedSteps } from "../../../main/crew/computer/api.js";
import { useCrewFeatureEvent } from "../view.js";
import { clock, COMPUTER, computerApi } from "./state.js";

/** Saved routines of computer steps: run one now (without the model), and, when managing, rename or delete. */
export function SavedStepsList({ botId, names, manage = false, report }: { botId?: string; names?: Map<string, string>; manage?: boolean; report: (problem: string) => void }) {
  const [list, setList] = useState<SavedSteps[] | null>(null);
  const [running, setRunning] = useState<string | null>(null);
  const [result, setResult] = useState("");
  const load = () => void computerApi.steps(botId).then(setList, () => setList([]));
  useEffect(load, [botId]);
  useCrewFeatureEvent(COMPUTER, "steps", load);
  if (!list?.length) return manage ? <p className="py-3 text-xs text-muted">Save a turn's computer steps from its card to run them again here.</p> : null;
  async function run(entry: SavedSteps) {
    setRunning(entry.id); setResult("");
    try { setResult(await computerApi.replaySteps(entry.botId, entry.id)); } catch (error) { report((error as Error).message); } finally { setRunning(null); }
  }
  const list_ = <ul className="screen-routines">{list.map((entry) => <li className="screen-routine" key={entry.id}>
    <span className="min-w-0 flex-1">
      {manage ? <input className="screen-routine-name" aria-label="Name" defaultValue={entry.name}
        onBlur={(event) => { if (event.target.value.trim() !== entry.name) void computerApi.renameSteps(entry.id, event.target.value).catch((error: Error) => report(error.message)); }} />
        : <span className="block truncate font-medium">{entry.name}</span>}
      <span className="block truncate text-[11px] text-muted">{names?.get(entry.botId) ? `${names.get(entry.botId)} · ` : ""}{entry.steps.length} steps{entry.lastRunAt ? ` · ran ${clock(entry.lastRunAt)}` : ""}</span>
    </span>
    <button type="button" className="button" disabled={running !== null} aria-label={`Run ${entry.name}`} onClick={() => void run(entry)}><Play size={12} aria-hidden />{running === entry.id ? "Running" : "Run"}</button>
    {manage && <button type="button" className="icon-button" aria-label={`Delete ${entry.name}`} onClick={() => void computerApi.removeSteps(entry.id).catch((error: Error) => report(error.message))}><Trash2 size={13} /></button>}
  </li>)}</ul>;
  return <section aria-label="Saved steps">
    {!manage && <h3>Saved steps</h3>}
    {list_}
    {result && <p className="screen-note" role="status">{result.split(". ")[0]}.</p>}
  </section>;
}
