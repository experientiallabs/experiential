import { useId, useState } from "react";
import { Check } from "lucide-react";
import { useT } from "../../locales/use-locale.js";

/** One question of a multi-question ask (the `questions` of a `question` event). */
export interface AskedQuestion { question: string; options: string[]; multiple?: boolean }

interface Draft { picked: string[]; other: string }

/** One question's answer: the picked options, then the typed text. */
export function draftAnswer(draft: Draft | undefined): string {
  return draft ? [...draft.picked, draft.other.trim()].filter(Boolean).join(", ") : "";
}

/** One answer message for several questions, the same shape the agent's own UI sends: each question, then its answer. */
export function composeAnswers(questions: readonly AskedQuestion[], answers: readonly string[]): string {
  if (questions.length === 1) return answers[0] ?? "";
  return questions.map((entry, index) => `${index + 1}. ${entry.question}\n${answers[index]?.trim() || "(no answer)"}`).join("\n\n");
}

/** The answers a composed message holds, per question in order; null when the message has another shape. */
export function parseAnswers(questions: readonly AskedQuestion[], text: string): string[] | null {
  if (questions.length === 1) return [text];
  const answers: string[] = [];
  let rest = text;
  for (const [index, entry] of questions.entries()) {
    const head = `${index + 1}. ${entry.question}\n`;
    if (!rest.startsWith(head)) return null;
    rest = rest.slice(head.length);
    const nextHead = index + 1 < questions.length ? `\n\n${index + 2}. ${questions[index + 1]!.question}\n` : null;
    const end = nextHead ? rest.indexOf(nextHead) : rest.length;
    if (end < 0) return null;
    answers.push(rest.slice(0, end));
    rest = nextHead ? rest.slice(end + 2) : "";
  }
  return answers;
}

/** Several questions a bot asked at once: one tab each, multi-select where allowed, one Send answers. */
export function MultiQuestionCard({ questions, botName, running, answer }: {
  questions: readonly AskedQuestion[]; botName: string; running: boolean; answer(text: string): void;
}) {
  const t = useT();
  const [tab, setTab] = useState(0);
  const [drafts, setDrafts] = useState<Draft[]>(() => questions.map(() => ({ picked: [], other: "" })));
  const base = useId();
  const answers = questions.map((_, index) => draftAnswer(drafts[index]));
  const answered = answers.filter(Boolean).length;
  const current = questions[tab]!;
  const draft = drafts[tab]!;
  const update = (next: Partial<Draft>) => setDrafts((all) => all.map((entry, index) => index === tab ? { ...entry, ...next } : entry));
  function pick(option: string) {
    if (running) return;
    if (current.multiple) {
      update({ picked: draft.picked.includes(option) ? draft.picked.filter((entry) => entry !== option) : [...draft.picked, option] });
      return;
    }
    update({ picked: [option], other: "" });
    const next = questions.findIndex((_, index) => index > tab && !answers[index]);
    if (next >= 0) setTab(next);
  }
  return <section className="crew-card" aria-label={t("chatui.question.questions")}>
    <p className="crew-card-meta">{t("chatui.question.has", { name: botName, count: questions.length })}</p>
    {questions.length > 1 && <div className="crew-card-tabs" role="tablist" aria-label={t("chatui.question.questions")}>
      {questions.map((_, index) => <button key={index} type="button" role="tab" id={`${base}-tab-${index}`} aria-controls={`${base}-panel`}
        aria-selected={index === tab} tabIndex={index === tab ? 0 : -1} className="crew-card-tab" onClick={() => setTab(index)}
        onKeyDown={(event) => {
          const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
          if (step) { event.preventDefault(); setTab((tab + step + questions.length) % questions.length); }
        }}>
        {answers[index] && <Check size={12} aria-label={t("chatui.question.answeredMark")} />}{t("chatui.question.n", { n: index + 1 })}
      </button>)}
    </div>}
    <div id={`${base}-panel`} role={questions.length > 1 ? "tabpanel" : undefined} aria-labelledby={questions.length > 1 ? `${base}-tab-${tab}` : undefined}
      className="crew-card-question flex flex-col gap-2">
      <p>{current.question}</p>
      {current.multiple && <p className="crew-card-meta">{t("chatui.question.all")}</p>}
      {current.options.length > 0 && <div className="crew-card-options" role="group" aria-label={t("chatui.question.choices")}>
        {current.options.map((option, index) => {
          const on = draft.picked.includes(option);
          return <button type="button" key={`${index}-${option}`} className="crew-card-option" disabled={running}
            role={current.multiple ? "checkbox" : "radio"} aria-checked={on} onClick={() => pick(option)}>
            <kbd aria-hidden>{on ? <Check size={12} /> : index < 9 ? index + 1 : ""}</kbd><span>{option}</span>
          </button>;
        })}
      </div>}
      <label htmlFor={`${base}-other-${tab}`} className="sr-only">{t("chatui.question.answerTo", { n: tab + 1 })}</label>
      <input id={`${base}-other-${tab}`} className="crew-card-input" value={draft.other} disabled={running} maxLength={4000}
        placeholder={current.options.length ? t("chatui.question.somethingElse") : t("chatui.question.type")}
        onChange={(event) => update(current.multiple ? { other: event.target.value } : { other: event.target.value, picked: [] })} />
    </div>
    <div className="crew-card-actions">
      <span className="crew-card-meta">{t("chatui.question.progress", { answered, total: questions.length })}</span>
      <span className="flex-1" />
      <button type="button" className="button primary" disabled={running || answered === 0}
        onClick={() => answer(composeAnswers(questions, answers))}>{t("chatui.question.sendAnswers")}</button>
    </div>
  </section>;
}

/** How a multi-question ask settled: each question with the user's answer. */
export function SettledAnswers({ questions, answers }: { questions: readonly AskedQuestion[]; answers: readonly string[] }) {
  const t = useT();
  return <ol className="crew-card-answers">
    {questions.map((entry, index) => {
      const value = answers[index] ?? "";
      const chose = value.split(", ").every((part) => entry.options.includes(part));
      return <li key={index}>
        <p className="crew-card-meta">{entry.question}</p>
        <p className="crew-card-result"><Check size={13} aria-hidden />{chose ? t("chatui.question.youChose") : t("chatui.question.youAnswered")}<span className="text-ink">{value}</span></p>
      </li>;
    })}
  </ol>;
}
