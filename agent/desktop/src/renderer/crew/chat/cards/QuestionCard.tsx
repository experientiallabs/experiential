import { useId, useState, type KeyboardEvent, type ReactNode } from "react";
import { Check } from "lucide-react";
import { MultiQuestionCard, parseAnswers, SettledAnswers, type AskedQuestion } from "./MultiQuestion.js";

const FOLD_AT = 280;

/**
 * A list of choices with keyboard shortcuts 1 to 9 and an optional free answer. Used by the
 * question card and by any card that offers choices that are not from a bot's question.
 */
export function OptionCard({ label, title, options, disabled = false, allowOther = true, otherLabel = "Something else", onPick, onDismiss }: {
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
    <div className="crew-card-options" role="group" aria-label="Choices">
      {options.map((option, index) => <button type="button" key={`${index}-${option}`} className="crew-card-option" disabled={disabled}
        aria-keyshortcuts={index < 9 ? String(index + 1) : undefined} onClick={() => onPick(option)}>
        {index < 9 && <kbd aria-hidden>{index + 1}</kbd>}<span>{option}</span>
      </button>)}
      {allowOther && !other && <button type="button" className="crew-card-option text-muted" disabled={disabled} onClick={() => setOther(true)}>
        <kbd aria-hidden /><span>{otherLabel}</span>
      </button>}
    </div>
    {allowOther && other && <form className="crew-card-other" onSubmit={(event) => { event.preventDefault(); submit(); }}>
      <label htmlFor={inputId} className="sr-only">Your answer</label>
      <input id={inputId} autoFocus value={draft} disabled={disabled} placeholder="Type your answer" maxLength={4000}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setOther(false); setDraft(""); } }} />
      <button type="submit" className="button primary" disabled={disabled || !draft.trim()}>Send</button>
    </form>}
    {onDismiss && <div className="crew-card-actions"><button type="button" className="crew-card-link" onClick={onDismiss}>Dismiss</button></div>}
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
  const [open, setOpen] = useState(false);
  const many = question.questions?.length && (question.questions.length > 1 || question.questions.some((entry) => entry.multiple)) ? question.questions : null;
  if (many) {
    if (answered !== null) {
      const answers = parseAnswers(many, answered);
      return <section className="crew-card crew-card-settled" aria-label="Answered questions">
        <p className="crew-card-meta">{botName} asked {many.length === 1 ? "a question" : `${many.length} questions`}</p>
        {answers ? <SettledAnswers questions={many} answers={answers} />
          : <p className="crew-card-result"><Check size={13} aria-hidden />You answered: <span className="text-ink">{answered}</span></p>}
      </section>;
    }
    if (stopped) return <section className="crew-card crew-card-settled" aria-label="Unanswered questions">
      <p className="crew-card-meta">{botName} asked {many.length === 1 ? "a question" : `${many.length} questions`}</p>
      <ol className="crew-card-answers">{many.map((entry, index) => <li key={index}><p className="crew-card-meta">{entry.question}</p></li>)}</ol>
      <p className="crew-card-result">Stopped before you answered</p>
    </section>;
    return <MultiQuestionCard questions={many} botName={botName} running={running} answer={answer} />;
  }
  const long = question.question.length > FOLD_AT;
  const body = <div className="crew-card-question">
    <p className="crew-card-meta">{botName} has a question</p>
    <p className={long && !open ? "crew-card-fold" : undefined}>{question.question}</p>
    {long && <button type="button" className="crew-card-link" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Show less" : "Show more"}</button>}
  </div>;
  if (answered !== null) {
    const chose = question.options.includes(answered);
    return <section className="crew-card crew-card-settled" aria-label="Answered question">
      {body}
      <p className="crew-card-result"><Check size={13} aria-hidden />{chose ? "You chose: " : "You answered: "}<span className="text-ink">{answered}</span></p>
    </section>;
  }
  if (stopped) return <section className="crew-card crew-card-settled" aria-label="Unanswered question">
    {body}
    <p className="crew-card-result">Stopped before you answered</p>
  </section>;
  return <OptionCard label="Question" title={body} options={question.options} disabled={running} onPick={answer} />;
}
