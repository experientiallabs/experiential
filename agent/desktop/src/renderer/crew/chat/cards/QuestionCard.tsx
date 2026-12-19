import { useId, useState, type KeyboardEvent, type ReactNode } from "react";
import { Check } from "lucide-react";
import { MultiQuestionCard, parseAnswers, SettledAnswers, type AskedQuestion } from "./MultiQuestion.js";
import { Button, Kbd } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";

const FOLD_AT = 280;

/**
 * A list of choices with keyboard shortcuts 1 to 9 and an optional free answer. Used by the
 * question card and by any card that offers choices that are not from a bot's question.
 */
export function OptionCard({ label, title, options, disabled = false, allowOther = true, otherLabel, onPick, onDismiss }: {
  /** The card's accessible name. */
  label: string;
  title?: ReactNode;
  options: readonly string[];
  disabled?: boolean;
  allowOther?: boolean;
  otherLabel?: string;
  onPick(text: string): void;
  onDismiss?(): void;
}) {
  const t = useT();
  const [other, setOther] = useState(false);
  const [draft, setDraft] = useState("");
  const inputId = useId();
  function pickByKey(event: KeyboardEvent<HTMLElement>) {
    if (disabled || event.target instanceof HTMLInputElement || event.metaKey || event.ctrlKey || event.altKey) return;
    const index = Number(event.key) - 1;
    if (Number.isInteger(index) && index >= 0 && index < Math.min(9, options.length)) {
      event.preventDefault();
      onPick(options[index]!);
    }
  }
  function submit() {
    const text = draft.trim();
    if (text && !disabled) onPick(text);
  }
  return <section className="crew-card" aria-label={label} onKeyDown={pickByKey}>
    {title}
    <div className="crew-card-options" role="group" aria-label={t("chatui.question.choices")}>
      {options.map((option, index) => <button type="button" key={`${index}-${option}`} className="crew-card-option" disabled={disabled}
        aria-keyshortcuts={index < 9 ? String(index + 1) : undefined} onClick={() => onPick(option)}>
        <span aria-hidden="true">{index < 9 ? <Kbd>{String(index + 1)}</Kbd> : <span className="crew-card-key-gap" />}</span><span>{option}</span>
      </button>)}
      {allowOther && !other && <button type="button" className="crew-card-option text-muted" disabled={disabled} onClick={() => setOther(true)}>
        <span className="crew-card-key-gap" aria-hidden="true" /><span>{otherLabel ?? t("chatui.question.somethingElse")}</span>
      </button>}
    </div>
    {allowOther && other && <form className="crew-card-other" onSubmit={(event) => { event.preventDefault(); submit(); }}>
      <label htmlFor={inputId} className="sr-only">{t("chatui.question.yourAnswer")}</label>
      <input id={inputId} autoFocus value={draft} disabled={disabled} placeholder={t("chatui.question.type")} maxLength={4000}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setOther(false); setDraft(""); } }} />
      <Button type="submit" size="sm" variant="primary" disabled={disabled || !draft.trim()}>{t("chatui.message.send")}</Button>
    </form>}
    {onDismiss && <div className="crew-card-actions"><button type="button" className="crew-card-link" onClick={onDismiss}>{t("chatui.question.dismiss")}</button></div>}
  </section>;
}

/** The question a bot asked with ask_user (one, or several at once), its choices, and how it settled. */
export function QuestionCard({ question, answered, running, answer, botName, stopped = false }: {
  question: { question: string; options: string[]; questions?: AskedQuestion[] };
  /** The user's answer, once the next message was sent. */
  answered: string | null;
  running: boolean;
  answer(text: string): void;
  botName: string;
  /** The turn was stopped before the user answered. */
  stopped?: boolean;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const many = question.questions?.length && (question.questions.length > 1 || question.questions.some((entry) => entry.multiple)) ? question.questions : null;
  if (many) {
    if (answered !== null) {
      const answers = parseAnswers(many, answered);
      return <section className="crew-card crew-card-settled" aria-label={t("chatui.question.answeredMany")}>
        <p className="crew-card-meta">{t("chatui.question.asked", { name: botName, count: many.length })}</p>
        {answers ? <SettledAnswers questions={many} answers={answers} />
          : <p className="crew-card-result"><Check size={13} aria-hidden />{t("chatui.question.youAnswered")}<span className="text-ink">{answered}</span></p>}
      </section>;
    }
    if (stopped) return <section className="crew-card crew-card-settled" aria-label={t("chatui.question.unansweredMany")}>
      <p className="crew-card-meta">{t("chatui.question.asked", { name: botName, count: many.length })}</p>
      <ol className="crew-card-answers">{many.map((entry, index) => <li key={index}><p className="crew-card-meta">{entry.question}</p></li>)}</ol>
      <p className="crew-card-result">{t("chatui.question.stopped")}</p>
    </section>;
    return <MultiQuestionCard questions={many} botName={botName} running={running} answer={answer} />;
  }
  const long = question.question.length > FOLD_AT;
  const body = <div className="crew-card-question">
    <p className="crew-card-meta">{t("chatui.question.has", { name: botName, count: 1 })}</p>
    <p className={long && !open ? "crew-card-fold" : undefined}>{question.question}</p>
    {long && <button type="button" className="crew-card-link" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? t("chatui.message.showLess") : t("chatui.question.showMore")}</button>}
  </div>;
  if (answered !== null) {
    const chose = question.options.includes(answered);
    return <section className="crew-card crew-card-settled" aria-label={t("chatui.question.answered")}>
      {body}
      <p className="crew-card-result"><Check size={13} aria-hidden />{chose ? t("chatui.question.youChose") : t("chatui.question.youAnswered")}<span className="text-ink">{answered}</span></p>
    </section>;
  }
  if (stopped) return <section className="crew-card crew-card-settled" aria-label={t("chatui.question.unanswered")}>
    {body}
    <p className="crew-card-result">{t("chatui.question.stopped")}</p>
  </section>;
  return <OptionCard label={t("chatui.question.label")} title={body} options={question.options} disabled={running} onPick={answer} />;
}
