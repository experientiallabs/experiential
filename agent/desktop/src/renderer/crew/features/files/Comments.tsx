import { useEffect, useRef, useState } from "react";
import type { CrewChat } from "../../../../shared.js";
import type { FilesApi, FilesComment, FilesCommentAnchor, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { formatWhen } from "./format.js";
import { filesPage } from "./state.js";
import { useT } from "../../locales/use-locale.js";
import { Button } from "../../../ui/index.js";

const api = crewFeature<FilesApi>("files");

/** Where a comment's "Send to" goes: a bot or channel, with the words the message uses for the file. */
export interface CommentTarget { chat: CrewChat; name: string; place: string }

/** The line `quote` starts on in `text` (1 is the first), or null when it is not there. */
export function lineOf(text: string, quote: string): number | null {
  const at = text.indexOf(quote);
  return at === -1 ? null : text.slice(0, at).split("\n").length;
}

/** Where a selection comment's words are now: still there, moved to another line, or gone. */
export function anchorState(comment: Pick<FilesComment, "quote" | "line">, text: string | undefined): { kind: "here" } | { kind: "moved"; line: number } | { kind: "gone" } | null {
  if (!comment.quote || text === undefined) return null;
  const line = lineOf(text, comment.quote);
  if (line === null) return { kind: "gone" };
  return comment.line && line !== comment.line ? { kind: "moved", line } : { kind: "here" };
}

const anchorLabel = (t: ReturnType<typeof useT>, anchor: FilesCommentAnchor | undefined) => !anchor ? null
  : anchor.kind === "page" ? t("knowledge.files.anchor.page", { page: anchor.page })
  : t(anchor.kind === "cells" ? "knowledge.files.anchor.cells" : "knowledge.files.anchor.passage");

const STATE_TEXT: Record<FilesComment["state"], string> = { open: "knowledge.files.state.open", inserted: "knowledge.files.state.inserted", resolved: "knowledge.files.state.resolved" };

/** Comments on one file: the list, and the form that adds one (for the whole file or a line). */
export function Comments({ root, path, composing, line, selection = null, closeComposer, target, chatKey, report, fileText }: {
  root: FilesRootKey; path: string; composing: boolean; line: number | null; closeComposer: () => void;
  /** The words a new comment is about, when the person selected some. */
  selection?: { quote: string; anchor: FilesCommentAnchor } | null;
  target: CommentTarget | null; chatKey: (chat: CrewChat) => string; report: (problem: string) => void;
  /** The file's text now, to find each comment's words again. */
  fileText?: string;
}) {
  const t = useT();
  const [comments, setComments] = useState<FilesComment[]>([]);
  const [text, setText] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const field = useRef<HTMLTextAreaElement>(null);
  const load = () => void api.comments(root).then((all) => setComments(all.filter((comment) => comment.path === path)), (error: Error) => setProblem(error.message));
  useEffect(load, [root, path]);
  useCrewFeatureEvent("files", "comments", load);
  useEffect(() => { if (composing) { setText(""); setProblem(null); field.current?.focus(); } }, [composing, line, selection]);

  async function add() {
    try {
      await api.addComment(root, path, line, text, selection ?? undefined);
      setText(""); closeComposer(); load();
    } catch (error) { setProblem((error as Error).message); }
  }
  async function change(comment: FilesComment, state: FilesComment["state"] | null) {
    try {
      if (state) await api.setComment(comment.id, state); else await api.removeComment(comment.id);
      load();
    } catch (error) { report((error as Error).message); }
  }
  function send(comment: FilesComment) {
    if (!target) return;
    const text = comment.quote ? t("knowledge.files.comment.aboutQuote", { place: target.place, quote: comment.quote, text: comment.text })
      : comment.line ? t("knowledge.files.comment.aboutLine", { place: target.place, line: String(comment.line), text: comment.text }) : t("knowledge.files.comment.about", { place: target.place, text: comment.text });
    filesPage.queue({ chatKey: chatKey(target.chat), text, commentId: comment.id, label: `${path.split("/").at(-1) ?? path}${comment.line ? `:${comment.line}` : ""}` });
  }
  const open = comments.filter((comment) => comment.state !== "resolved");
  const resolved = comments.filter((comment) => comment.state === "resolved");
  if (!composing && !comments.length) return null;
  return <section className="files-comments" aria-label={t("knowledge.files.comments")}>
    <h4>{t("knowledge.files.comments")}</h4>
    {composing && <form className="files-comment-form" onSubmit={(event) => { event.preventDefault(); void add(); }}>
      <span className="files-meta">{selection ? anchorLabel(t, selection.anchor) : line ? t("knowledge.files.line", { line: String(line) }) : t("knowledge.files.wholeFile")}</span>
      {selection && <blockquote className="files-comment-quote">{selection.quote}</blockquote>}
      <textarea ref={field} aria-label={t("knowledge.files.comment")} placeholder={t("knowledge.files.commentPlaceholder")} rows={3} value={text} maxLength={4000}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Escape") { event.stopPropagation(); closeComposer(); }
          else if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); void add(); }
        }} />
      {problem && <p role="alert" className="files-problem">{problem}</p>}
      <div className="files-actions"><Button size="sm" onClick={closeComposer}>{t("common.cancel")}</Button>
        <Button type="submit" size="sm" variant="primary" disabled={!text.trim()}>{t("knowledge.files.addComment")}</Button></div>
    </form>}
    {[...open, ...resolved].map((comment) => {
      const where = anchorState(comment, fileText);
      return <article key={comment.id} className="files-comment" data-state={comment.state}>
      <div className="files-meta">{[anchorLabel(t, comment.anchor) ?? (comment.line ? t("knowledge.files.line", { line: String(comment.line) }) : t("knowledge.files.wholeFile")),
        formatWhen(comment.createdAt), t(STATE_TEXT[comment.state])].join(" · ")}</div>
      {comment.quote && <blockquote className="files-comment-quote" data-gone={where?.kind === "gone" ? "" : undefined}>{comment.quote}</blockquote>}
      {where?.kind === "gone" && <p className="files-meta">{t("knowledge.files.anchor.gone")}</p>}
      {where?.kind === "moved" && <p className="files-meta">{t("knowledge.files.anchor.moved", { line: String(where.line) })}</p>}
      <p>{comment.text}</p>
      <div className="files-links">
        {comment.state !== "resolved" && target && <button type="button" onClick={() => send(comment)}>{t("knowledge.files.sendTo", { name: target.name })}</button>}
        <button type="button" onClick={() => void change(comment, comment.state === "resolved" ? "open" : "resolved")}>{t(comment.state === "resolved" ? "knowledge.files.reopen" : "knowledge.files.resolve")}</button>
        <button type="button" onClick={() => void change(comment, null)}>{t("common.remove")}</button>
      </div>
    </article>;
    })}
  </section>;
}
