import { useState } from "react";
import { FileText } from "lucide-react";
import type { Turn } from "../../../../shared.js";
import { fileSize, openFilePane, turnFileChanges } from "./turn-files.js";

const SHOWN = 6;

/** The files the bot created or changed in one turn, as one card with Open and Show in folder. */
export function TurnFiles({ turn, conversationId, previous }: { turn: Turn; conversationId: string; previous: Turn | undefined }) {
  const files = turnFileChanges(turn, previous);
  const [all, setAll] = useState(false);
  const [problem, setProblem] = useState("");
  if (!files.length) return null;
  const shown = all ? files : files.slice(0, SHOWN);
  const created = files.filter((file) => file.status === "new").length;
  const summary = created === files.length ? `${files.length === 1 ? "1 file" : `${files.length} files`} created`
    : created === 0 ? `${files.length === 1 ? "1 file" : `${files.length} files`} changed`
    : `${created} created, ${files.length - created} changed`;
  return <section className="crew-card crew-turn-files" aria-label="Files from this turn">
    <p className="crew-card-meta">{summary}</p>
    <ul>{shown.map((file) => {
      const slash = file.path.lastIndexOf("/");
      return <li key={file.path} className="crew-turn-file">
        <FileText size={14} aria-hidden className="text-muted" />
        <button type="button" className="crew-turn-file-name" title={file.path} onClick={() => openFilePane(conversationId, file.path)}>
          {slash >= 0 && <span className="text-muted">{file.path.slice(0, slash + 1)}</span>}{file.path.slice(slash + 1)}
        </button>
        <span className="crew-card-meta">{file.status === "new" ? "New" : "Changed"}{file.size !== null ? ` · ${fileSize(file.size)}` : ""}</span>
        <span className="crew-turn-file-actions">
          <button type="button" className="crew-card-link" aria-label={`Open ${file.path}`} onClick={() => openFilePane(conversationId, file.path)}>Open</button>
          <button type="button" className="crew-card-link" aria-label={`Show ${file.path} in folder`}
            onClick={() => { setProblem(""); window.desktop.reveal(conversationId, file.path).catch((error: Error) => setProblem(error.message)); }}>Show in folder</button>
        </span>
      </li>;
    })}</ul>
    {files.length > SHOWN && <button type="button" className="crew-card-link" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${files.length}`}</button>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}
