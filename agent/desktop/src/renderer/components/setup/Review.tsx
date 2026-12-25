import type { Choice, PlanItem, SetupPlan } from "../../../main/setup/types.js";
import { ITEM_GROUPS } from "../../../main/setup/types.js";
import { Checkbox, Segmented } from "../../ui/index.js";
import { useT } from "../../crew/locales/use-locale.js";

/** The choices a plan starts with: checked items are added (a name already here keeps both), the rest skipped. */
export function initialChoices(plan: SetupPlan): Record<string, Choice> {
  return Object.fromEntries(plan.items.map((item) => [item.id, !item.checked ? "skip" : item.state === "conflict" ? "keepBoth" : "add"]));
}

const onChoice = (item: PlanItem): Choice => item.state === "conflict" ? "keepBoth" : "add";

/**
 * The review before anything is written: one group per kind (Bots, Memory, Skills, Connectors,
 * Instructions...), a checkbox per group and per item, one line each. A name already here offers
 * Keep both or Replace; unchecking skips it. Groups this app does not keep show one line instead.
 */
export function Review({ plan, choices, setChoices }: { plan: SetupPlan; choices: Record<string, Choice>; setChoices(next: Record<string, Choice>): void }) {
  const t = useT();
  const set = (changes: Record<string, Choice>) => setChoices({ ...choices, ...changes });
  const groups = ITEM_GROUPS.map((group) => ({ group, items: plan.items.filter((item) => item.group === group && !item.unsupported) })).filter((entry) => entry.items.length);
  const unsupported = plan.items.some((item) => item.unsupported);
  // Instructions from an answer or a file carry where they came from, in the window's words.
  const origins: Record<string, string> = { assistant: t("setup.review.fromAi"), file: t("setup.review.fromFile") };
  const name = (item: PlanItem) => item.name === "about" && (item.id.endsWith(":-1")) ? t("setup.review.about")
    : item.group === "instructions" && origins[item.name] ? origins[item.name]! : item.name;
  const detail = (item: PlanItem) => item.group === "memory" && /^\d+$/.test(item.detail) ? t("setup.review.notes", { count: Number(item.detail) }) : item.detail;
  // Nothing left to bring in still says what was left out and why.
  if (!groups.length && !unsupported) return <div>
    <p className="setup-line">{t("setup.review.empty")}</p>
    {plan.notes.length > 0 && <div className="setup-notes">{plan.notes.map((note) => <p key={note.key} className="setup-line">{t(note.key, note.params)}</p>)}</div>}
  </div>;
  return <div>
    {groups.map(({ group, items }) => {
      const on = items.filter((item) => choices[item.id] !== "skip").length;
      return <section key={group} className="setup-group" aria-label={t(`setup.group.${group}`)} data-group={group}>
        <div className="setup-group-head">
          <Checkbox label={t(`setup.group.${group}`)} checked={on === items.length} indeterminate={on > 0 && on < items.length}
            aria-label={t("setup.review.all", { group: t(`setup.group.${group}`) })}
            onChange={(event) => set(Object.fromEntries(items.map((item) => [item.id, event.target.checked ? onChoice(item) : "skip"])))} />
        </div>
        <div className="setup-items">{items.map((item) => {
          const choice = choices[item.id] ?? "skip";
          return <div key={item.id} className="setup-item" data-item={item.id}>
            <Checkbox checked={choice !== "skip"} onChange={(event) => set({ [item.id]: event.target.checked ? onChoice(item) : "skip" })}
              label={<>{name(item)}{item.detail && <span className="setup-item-detail"> {detail(item)}</span>}</>} />
            {item.state === "same" && choice === "skip" && <span className="setup-item-tag">{t("setup.review.same")}</span>}
            {item.needsSignIn && <span className="setup-item-tag" data-warn>{t("setup.review.needsSignIn")}</span>}
            {item.state === "conflict" && choice !== "skip" && <Segmented<Choice> size="sm" label={t("setup.review.exists", { name: name(item) })} value={choice}
              onChange={(value) => set({ [item.id]: value })}
              options={[{ value: "keepBoth", label: t("setup.review.keepBoth") }, { value: "replace", label: t("setup.review.replace") }]} />}
          </div>;
        })}</div>
      </section>;
    })}
    <div className="setup-notes">
      {plan.items.some((item) => ["skills", "connectors"].includes(item.group)) && <p className="setup-line">{t("setup.review.landOff")}</p>}
      {plan.items.some((item) => item.group === "automations" && !item.unsupported) && <p className="setup-line">{t("setup.review.paused")}</p>}
      {plan.secretsLeftOut > 0 && <p className="setup-line">{t("setup.review.secrets", { count: plan.secretsLeftOut })}</p>}
      {unsupported && <p className="setup-line">{t("setup.review.crewOnly")}</p>}
      {plan.notes.map((note) => <p key={note.key} className="setup-line">{t(note.key, note.params)}</p>)}
    </div>
  </div>;
}
