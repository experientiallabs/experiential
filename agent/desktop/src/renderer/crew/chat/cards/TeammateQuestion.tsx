import { useContext } from "react";
import { MessageCircleQuestion } from "lucide-react";
import type { TeammateQuestion as Question } from "../activity/handoffs.js";
import { CrewViewContext } from "../../view.js";

/** The message box text for answering a teammate's question yourself, addressed to it. */
export function answerYourselfText(handle: string, question: string): string {
  return `@${handle} About your question ("${question}"): `;
}

/** The message box text for asking the lead to change the answer it picked. */
export function changeAnswerText(teammate: string, question: string): string {
  return `For ${teammate}'s question ("${question}"), use this answer instead: `;
}

/**
 * A teammate's question to its lead, drawn inside its hand-off card: the question, and either the
 * answer the lead picked or that it waits. "Answer yourself" and "Change" put a reply in the
 * message box. `insert` defaults to the Crew window's message box.
 */
export function TeammateQuestion({ question, teammate, handle, lead, running, insert }: {
  question: Question;
  /** The teammate's display name. */
  teammate: string;
  /** The teammate's mention handle (its agent name). */
  handle: string;
  /** The lead's display name. */
  lead: string;
  running: boolean;
  insert?(text: string): void;
}) {
  const view = useContext(CrewViewContext);
  const put = insert ?? view?.insert;
  return <div className="crew-teammate-question" role="group" aria-label={`${teammate}'s question`}>
    <p className="crew-card-meta"><MessageCircleQuestion size={12} aria-hidden /> {teammate} asked {lead}</p>
    <p className="text-[13px] text-ink">{question.question}</p>
    {question.options.length > 0 && !question.answer && <p className="crew-card-meta">{question.options.join(" or ")}</p>}
    {question.answer
      ? <p className="crew-card-result">Picked by {lead}: <span className="text-ink">{question.answer}</span></p>
      : <p className="crew-card-result">{running ? `Waiting for ${lead} to answer` : `${lead} did not pick an answer`}</p>}
    {put && <div className="crew-card-actions">
      <button type="button" className="crew-card-link" onClick={() => put(answerYourselfText(handle, question.question))}>Answer yourself</button>
      {question.answer && <button type="button" className="crew-card-link" onClick={() => put(changeAnswerText(teammate, question.question))}>Change</button>}
    </div>}
  </div>;
}
