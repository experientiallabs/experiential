import { useState } from "react";
import { Quote, X } from "lucide-react";
import { Button, Dialog } from "../../ui/index.js";
import { CITATION_COMMENT_LIMIT, type Citation } from "../chat/message-model.js";
import { useT } from "../locales/use-locale.js";

const short = (text: string) => text.length > 48 ? `${text.slice(0, 47).trimEnd()}…` : text;

/** The citations waiting in the message box: one chip each (click to edit its comment), with remove. */
export function CitationChips({ citations, change }: { citations: readonly Citation[]; change(next: Citation[]): void }) {
  const t = useT();
  const [editing, setEditing] = useState<number | null>(null);
  if (!citations.length) return null;
  const entry = editing === null ? null : citations[editing];
  return <div className="crew-citations" role="list" aria-label={t("chatActions.citations")}>
    {citations.map((citation, index) => <span key={index} role="listitem" className="crew-mode-chip crew-citation-draft">
      <button type="button" title={citation.quote} aria-label={t("chatActions.citationEdit", { quote: short(citation.quote) })} onClick={() => setEditing(index)}>
        <Quote size={12} aria-hidden="true" className="flex-none" /><span className="min-w-0 truncate">{short(citation.quote)}{citation.comment ? <span className="text-muted"> · {short(citation.comment)}</span> : null}</span>
      </button>
      <button type="button" aria-label={t("chatActions.citationRemove", { quote: short(citation.quote) })} onClick={() => change(citations.filter((_, at) => at !== index))}><X size={12} /></button>
    </span>)}
    {entry && editing !== null && <CitationDialog citation={entry} close={() => setEditing(null)}
      save={(comment) => { change(citations.map((item, at) => at === editing ? { quote: item.quote, ...comment.trim() ? { comment: comment.trim() } : {} } : item)); setEditing(null); }}
      remove={() => { change(citations.filter((_, at) => at !== editing)); setEditing(null); }} />}
  </div>;
}

/** A citation's details: the passage, and the comment that goes with it (editable, or removed). */
function CitationDialog({ citation, close, save, remove }: { citation: Citation; close(): void; save(comment: string): void; remove(): void }) {
  const t = useT();
  const [comment, setComment] = useState(citation.comment ?? "");
  return <Dialog title={t("chatActions.citationDetails")} onClose={close} onSubmit={(event) => { event.preventDefault(); save(comment); }} dirty={comment !== (citation.comment ?? "")}
    footer={<>
      <Button variant="ghost" onClick={remove}>{t("chatActions.citationRemoveShort")}</Button>
      <span className="flex-1" />
      <Button onClick={close}>{t("common.cancel")}</Button>
      <Button type="submit" variant="primary">{t("chatActions.citationSave")}</Button>
    </>}>
    <blockquote className="crew-citation-quote">{citation.quote}</blockquote>
    <label className="crew-field">{t("chatActions.citationComment")}
      <textarea rows={4} maxLength={CITATION_COMMENT_LIMIT} value={comment} autoFocus onChange={(event) => setComment(event.target.value)} />
    </label>
  </Dialog>;
}
