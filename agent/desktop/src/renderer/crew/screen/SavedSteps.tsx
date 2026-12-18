import { useEffect, useState } from "react";
import { Play, Trash2 } from "lucide-react";
import type { SavedSteps } from "../../../main/crew/computer/api.js";
import { useT } from "../locales/use-locale.js";
import { useCrewFeatureEvent } from "../view.js";
import { clock, COMPUTER, computerApi } from "./state.js";
import { SavedChip } from "./FrameStrip.js";

/** Saved routines of computer steps: run one now (without the model), and, when managing, rename or delete. */
export function SavedStepsList({ botId, names, manage = false, report }: { botId?: string; names?: Map<string, string>; manage?: boolean; report: (problem: string) => void }) {
  const t = useT();
  const [list, setList] = useState<SavedSteps[] | null>(null);
  const [running, setRunning] = useState<string | null>(null);
  const [result, setResult] = useState("");
  const load = () => void computerApi.steps(botId).then(setList, () => setList([]));
  useEffect(load, [botId]);
  useCrewFeatureEvent(COMPUTER, "steps", load);
  if (!list?.length) return manage ? <p className="py-3 text-xs text-muted">{t("browser.screen.saved.empty")}</p> : null;
  async function run(entry: SavedSteps) {
    setRunning(entry.id); setResult("");
    try { setResult(await computerApi.replaySteps(entry.botId, entry.id)); } catch (error) { report((error as Error).message); } finally { setRunning(null); }
  }
  const list_ = <ul className="screen-routines">{list.map((entry) => <li className="screen-routine" key={entry.id}>
    <span className="min-w-0 flex-1">
      {manage ? <input className="screen-routine-name" aria-label={t("browser.screen.saved.name")} defaultValue={entry.name}
        onBlur={(event) => { if (event.target.value.trim() !== entry.name) void computerApi.renameSteps(entry.id, event.target.value).catch((error: Error) => report(error.message)); }} />
        : <span className="block truncate font-medium">{entry.name}</span>}
      <span className="block truncate text-[11px] text-muted">{names?.get(entry.botId) ? `${names.get(entry.botId)} · ` : ""}{t("browser.screen.saved.count", { count: entry.steps.length })}{entry.lastRunAt ? ` · ${t("browser.screen.saved.ran", { time: clock(entry.lastRunAt) })}` : ""}</span>
    </span>
    <button type="button" className="button" disabled={running !== null} aria-label={t("browser.screen.saved.runName", { name: entry.name })} onClick={() => void run(entry)}><Play size={12} aria-hidden />{running === entry.id ? t("browser.screen.saved.running") : t("browser.screen.saved.run")}</button>
    {manage && <button type="button" className="icon-button" aria-label={t("browser.profiles.delete", { name: entry.name })} onClick={() => void computerApi.removeSteps(entry.id).catch((error: Error) => report(error.message))}><Trash2 size={13} /></button>}
  </li>)}</ul>;
  return <section aria-label={t("browser.screen.settings.savedSteps")}>
    {!manage && <h3>{t("browser.screen.settings.savedSteps")}</h3>}
    {list_}
    {result && <p className="screen-note" role="status">{result.split(". ")[0]}.</p>}
  </section>;
}

/** A bot's `computer_run_steps` call in the transcript: "Repeated saved steps · no AI" with Forget, or what stopped it. */
export function RepeatedSteps({ tool, botId }: { tool: { args: Record<string, unknown>; output: string; done: boolean; error: boolean }; botId?: string }) {
  const t = useT();
  const [id, setId] = useState<string | null>(null);
  const name = typeof tool.args.name === "string" ? tool.args.name.trim().toLowerCase() : "";
  useEffect(() => {
    if (!botId || !name) return;
    void computerApi.steps(botId).then((list) => setId(list.find((entry) => entry.id === name || entry.name.toLowerCase() === name)?.id ?? null), () => {});
  }, [botId, name]);
  if (!tool.done) return <p className="screen-steps-foot text-muted" role="status">{t("screen.steps.repeating")}</p>;
  if (tool.error) return <p className="screen-steps-foot text-danger" role="alert">{tool.output.trim() || t("screen.steps.repeatFailed")}</p>;
  return <SavedChip id={id} kind="repeated" />;
}
