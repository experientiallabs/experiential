import { useRef, useState } from "react";
import type { Department } from "../../../../crew-departments.js";
import { crewEfforts, type CrewBot, type CrewEffort } from "../../../../shared.js";
import { APPROVAL_LEVELS, type ApprovalLevel } from "../../../../crew-chat-cards-types.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import { Select } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { FormDialog } from "./dialogs.js";
import { t as translate, useT } from "../../locales/use-locale.js";
import { membersOf, message } from "./store.js";

export type BulkVerdict = { kind: "change" } | { kind: "same" } | { kind: "skip"; reason: string };
/** A bulk change: a model, an effort and an approval level; empty fields keep each bot's own. */
export interface BulkChange { model: string; effort: CrewEffort | "auto" | ""; approval: ApprovalLevel | "" }
const effortOf = (change: BulkChange) => change.effort === "auto" ? null : change.effort || undefined;
/** What one bot gets from a bulk change. */
export function bulkVerdict(bot: CrewBot, change: BulkChange, busy: boolean): BulkVerdict {
  const effort = effortOf(change);
  const differs = (change.model && bot.model !== change.model) || (effort !== undefined && bot.settings.reasoningEffort !== effort)
    || (change.approval && bot.settings.approval.level !== change.approval);
  if (!differs) return { kind: "same" };
  if (busy) return { kind: "skip", reason: translate("teams.bulk.busy") };
  return { kind: "change" };
}
/** "2 applied · 1 already set · 1 skipped". */
export function bulkSummary(applied: number, unchanged: number, skipped: number): string {
  return translate("teams.bulk.summary", { applied: applied, unchanged: unchanged, skipped: skipped });
}

/** Settings for every bot of a department, applied one bot at a time with each bot's own checks. */
export function BulkSettings({ view, department }: { view: CrewView; department: Department }) {
  const t = useT();
  const modelName = useModelName();
  const bots = membersOf(department, view.roster.bots);
  const [model, setModel] = useState("");
  const [effort, setEffort] = useState<BulkChange["effort"]>("");
  const [approval, setApproval] = useState<ApprovalLevel | "">("");
  const change: BulkChange = { model, effort, approval };
  const [progress, setProgress] = useState<{ done: number; result?: string; problems: string[] } | null>(null);
  const verdicts = bots.map((bot) => ({ bot, verdict: bulkVerdict(bot, change, view.activity({ kind: "bot", id: bot.id }).working) }));
  const changing = verdicts.filter((entry) => entry.verdict.kind === "change");
  const finished = progress?.result !== undefined;
  async function apply() {
    if (finished) return;
    let applied = 0, skipped = verdicts.filter((entry) => entry.verdict.kind === "skip").length;
    const problems: string[] = [];
    setProgress({ done: 0, problems });
    for (const { bot } of changing) {
      try {
        const effortValue = effortOf(change);
        await window.desktop.crew.patchBot(bot.id, { ...(model ? { model } : {}), settings: {
          ...(effortValue !== undefined ? { reasoningEffort: effortValue } : {}), ...(approval ? { approval: { level: approval, allowlist: bot.settings.approval.allowlist } } : {}) } });
        applied += 1;
      } catch (error) { skipped += 1; problems.push(t("teams.bulk.problem", { name: bot.name, problem: message(error) })); }
      setProgress({ done: applied + problems.length, problems });
    }
    await view.refresh();
    setProgress({ done: changing.length, problems, result: bulkSummary(applied, verdicts.filter((entry) => entry.verdict.kind === "same").length, skipped) });
  }
  const applying = useRef(false);
  return <FormDialog title={t("teams.bulk.title", { name: department.name })} action={finished ? t("run.complete") : t("teams.bulk.apply", { count: changing.length })}
    disabled={!finished && (!changing.length || progress !== null)}
    stay={() => applying.current} submit={async () => { applying.current = !finished; await apply(); }}>
    <div className="crew-field">{t("crew.editor.model")}
      <Select label={t("teams.bulk.modelLabel")} value={model} disabled={progress !== null} onChange={setModel}
        options={[{ value: "", label: t("teams.bulk.keepModel") }, ...view.state.models.map((entry) => ({ value: entry.id, label: modelName(entry.id) }))]} />
    </div>
    <div className="crew-field">{t("shellui.settings.row.reasoningEffort")}
      <Select<BulkChange["effort"]> label={t("shellui.settings.row.reasoningEffort")} value={effort} disabled={progress !== null} onChange={setEffort}
        options={[{ value: "", label: t("roster.bulk.keep") }, { value: "auto", label: t("shellui.effort.auto") }, ...crewEfforts.map((entry) => ({ value: entry, label: t(`shellui.effort.${entry}`) }))]} />
    </div>
    <div className="crew-field">{t("chatui.approvalLevel.label")}
      <Select<ApprovalLevel | ""> label={t("chatui.approvalLevel.label")} value={approval} disabled={progress !== null} onChange={setApproval}
        options={[{ value: "", label: t("roster.bulk.keep") }, ...APPROVAL_LEVELS.map((level) => ({ value: level, label: t(`chatui.approvalLevel.${level}`) }))]} />
      {/* Full access lets every bot here act without asking: said where it is chosen, before Apply. */}
      {approval === "full" && <span className="crew-field-hint text-danger" role="note">{t("roster.bulk.fullWarning", { count: changing.length, name: department.name })}</span>}
    </div>
    <div className="crew-field">{t("teams.bulk.rows")}
      <ul className="crew-bulk-rows" aria-label={t("teams.bulk.rows")}>
        {verdicts.map(({ bot, verdict }) => <li key={bot.id}>
          <BotAvatar bot={bot} size={20} />
          <span className="min-w-0 flex-1 truncate font-normal">{bot.name}</span>
          <span className="text-xs font-normal text-muted" data-kind={verdict.kind}>{verdict.kind === "change" ? t("teams.bulk.willChange") : verdict.kind === "same" ? t("teams.bulk.alreadySet") : t("teams.bulk.skipped", { reason: verdict.reason })}</span>
        </li>)}
      </ul>
    </div>
    {progress && <p role="status" className="text-xs font-normal text-muted">{progress.result ?? t("teams.bulk.progress", { done: progress.done, total: changing.length })}</p>}
    {progress?.problems.map((problem) => <p key={problem} className="text-xs font-normal text-danger">{problem}</p>)}
  </FormDialog>;
}
