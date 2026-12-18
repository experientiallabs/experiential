import { useRef, useState } from "react";
import type { Department } from "../../../../crew-departments.js";
import type { CrewBot } from "../../../../shared.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { Dialog } from "./dialogs.js";
import { membersOf, message } from "./store.js";

export type BulkVerdict = { kind: "change" } | { kind: "same" } | { kind: "skip"; reason: string };
/** What one bot gets from a bulk model change. */
export function bulkVerdict(bot: CrewBot, model: string, busy: boolean): BulkVerdict {
  if (!model || bot.model === model) return { kind: "same" };
  if (busy) return { kind: "skip", reason: "busy. Stop its turn, then try again" };
  return { kind: "change" };
}
/** "2 applied · 1 already set · 1 skipped". */
export function bulkSummary(applied: number, unchanged: number, skipped: number): string {
  return `${applied} applied · ${unchanged} already set · ${skipped} skipped`;
}

/** Settings for every bot of a department, applied one bot at a time with each bot's own checks. */
export function BulkSettings({ view, department }: { view: CrewView; department: Department }) {
  const modelName = useModelName();
  const bots = membersOf(department, view.roster.bots);
  const [model, setModel] = useState("");
  const [progress, setProgress] = useState<{ done: number; result?: string; problems: string[] } | null>(null);
  const verdicts = bots.map((bot) => ({ bot, verdict: bulkVerdict(bot, model, view.activity({ kind: "bot", id: bot.id }).working) }));
  const changing = verdicts.filter((entry) => entry.verdict.kind === "change");
  const finished = progress?.result !== undefined;
  async function apply() {
    if (finished) return;
    let applied = 0, skipped = verdicts.filter((entry) => entry.verdict.kind === "skip").length;
    const problems: string[] = [];
    setProgress({ done: 0, problems });
    for (const { bot } of changing) {
      try {
        await window.desktop.crew.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model, color: bot.color });
        applied += 1;
      } catch (error) { skipped += 1; problems.push(`${bot.name}: ${message(error)}`); }
      setProgress({ done: applied + problems.length, problems });
    }
    await view.refresh();
    setProgress({ done: changing.length, problems, result: bulkSummary(applied, verdicts.filter((entry) => entry.verdict.kind === "same").length, skipped) });
  }
  const applying = useRef(false);
  return <Dialog title={`Settings for all bots in ${department.name}`} action={finished ? "Done" : changing.length === 1 ? "Apply to 1 bot" : `Apply to ${changing.length} bots`}
    disabled={!finished && (!changing.length || progress !== null)}
    stay={() => applying.current} submit={async () => { applying.current = !finished; await apply(); }}>
    <p className="text-xs font-normal leading-5 text-muted">Applies to the {bots.length} {bots.length === 1 ? "bot" : "bots"} in {department.name}, one at a time, with each bot's own checks.</p>
    <label className="crew-field">Model
      <select value={model} disabled={progress !== null} onChange={(event) => setModel(event.target.value)} aria-label="Model for every bot">
        <option value="">Keep each bot's model</option>
        {view.state.models.map((entry) => <option key={entry.id} value={entry.id}>{modelName(entry.id)}</option>)}
      </select>
    </label>
    <div className="crew-field">What each bot gets
      <ul className="crew-bulk-rows" aria-label="What each bot gets">
        {verdicts.map(({ bot, verdict }) => <li key={bot.id}>
          <BotAvatar bot={bot} size={20} />
          <span className="min-w-0 flex-1 truncate font-normal">{bot.name}</span>
          <span className="text-[11px] font-normal text-muted" data-kind={verdict.kind}>{verdict.kind === "change" ? "Will change" : verdict.kind === "same" ? "Already set" : `Skipped: ${verdict.reason}`}</span>
        </li>)}
      </ul>
    </div>
    {progress && <p role="status" className="text-xs font-normal text-muted">{progress.result ?? `${progress.done} of ${changing.length}…`}</p>}
    {progress?.problems.map((problem) => <p key={problem} className="text-xs font-normal text-danger">{problem}</p>)}
  </Dialog>;
}
