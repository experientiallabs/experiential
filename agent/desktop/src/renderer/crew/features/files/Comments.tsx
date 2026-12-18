import { useEffect, useRef, useState } from "react";
import type { CrewChat } from "../../../../shared.js";
import type { FilesApi, FilesComment, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { formatWhen } from "./format.js";
import { filesPage } from "./state.js";

const api = crewFeature<FilesApi>("files");

/** Where a comment's "Send to" goes: a bot or channel, with the words the message uses for the file. */
export interface CommentTarget { chat: CrewChat; name: string; place: string }

const STATE_TEXT: Record<FilesComment["state"], string> = { open: "Not sent", inserted: "In the message box", resolved: "Resolved" };

/** Comments on one file: the list, and the form that adds one (for the whole file or a line). */
export function Comments({ root, path, composing, line, closeComposer, target, chatKey, report }: {
  root: FilesRootKey; path: string; composing: boolean; line: number | null; closeComposer: () => void;
  target: CommentTarget | null; chatKey: (chat: CrewChat) => string; report: (problem: string) => void;
}) {
  const [comments, setComments] = useState<FilesComment[]>([]);
  const [text, setText] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const field = useRef<HTMLTextAreaElement>(null);
  const load = () => void api.comments(root).then((all) => setComments(all.filter((comment) => comment.path === path)), (error: Error) => setProblem(error.message));
  useEffect(load, [root, path]);
  useCrewFeatureEvent("files", "comments", load);
  useEffect(() => { if (composing) { setText(""); setProblem(null); field.current?.focus(); } }, [composing, line]);

  async function add() {
    try {
      await api.addComment(root, path, line, text);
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
    const where = `${target.place}${comment.line ? `, line ${comment.line}` : ""}`;
    filesPage.queue({ chatKey: chatKey(target.chat), text: `About ${where}: ${comment.text}`, commentId: comment.id, label: `${path.split("/").at(-1) ?? path}${comment.line ? `:${comment.line}` : ""}` });
  }
  const open = comments.filter((comment) => comment.state !== "resolved");
  const resolved = comments.filter((comment) => comment.state === "resolved");
  if (!composing && !comments.length) return null;
  return <section className="files-comments" aria-label="Comments">
    <h4>Comments{open.length ? ` · ${open.length}` : ""}</h4>
    {composing && <form className="files-comment-form" onSubmit={(event) => { event.preventDefault(); void add(); }}>
      <span className="files-meta">{line ? `Line ${line}` : "Whole file"}</span>
      <textarea ref={field} aria-label="Comment" placeholder="What should change here?" rows={3} value={text} maxLength={4000}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Escape") { event.stopPropagation(); closeComposer(); }
          else if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); void add(); }
        }} />
      {problem && <p role="alert" className="files-problem">{problem}</p>}
      <div className="files-actions"><button type="button" className="button" onClick={closeComposer}>Cancel</button>
        <button type="submit" className="button primary" disabled={!text.trim()}>Add comment</button></div>
    </form>}
    {[...open, ...resolved].map((comment) => <article key={comment.id} className="files-comment" data-state={comment.state}>
      <div className="files-meta">{comment.line ? `Line ${comment.line}` : "Whole file"} · {formatWhen(comment.createdAt)} · {STATE_TEXT[comment.state]}</div>
      <p>{comment.text}</p>
      <div className="files-links">
        {comment.state !== "resolved" && target && <button type="button" onClick={() => send(comment)}>Send to {target.name}</button>}
        <button type="button" onClick={() => void change(comment, comment.state === "resolved" ? "open" : "resolved")}>{comment.state === "resolved" ? "Reopen" : "Resolve"}</button>
        <button type="button" onClick={() => void change(comment, null)}>Remove</button>
      </div>
    </article>)}
  </section>;
}
