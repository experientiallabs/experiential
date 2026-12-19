import { useState } from "react";
import { FileText } from "lucide-react";
import type { Turn } from "../../../../shared.js";
import { fileSize, openFilePane, turnFileChanges } from "./turn-files.js";
import { useT } from "../../locales/use-locale.js";
import { Card } from "../../../ui/index.js";

const SHOWN = 6;

/** The files the bot created or changed in one turn, as one card with Open and Show in folder. */
export function TurnFiles({ turn, conversationId, previous }: { turn: Turn; conversationId: string; previous: Turn | undefined }) {
  const t = useT();
  const files = turnFileChanges(turn, previous);
  const [all, setAll] = useState(false);
  const [problem, setProblem] = useState("");
  if (!files.length) return null;
  const shown = all ? files : files.slice(0, SHOWN);
  const created = files.filter((file) => file.status === "new").length;
  const summary = created === files.length ? t("chatui.files.created", { count: files.length })
    : created === 0 ? t("chatui.activity.filesChanged", { count: files.length })
    : t("chatui.files.mixed", { created, changed: files.length - created });
  return <Card className="crew-turn-files" aria-label={t("chatui.files.label")}>
    <p className="crew-card-meta">{summary}</p>
    <ul>{shown.map((file) => {
      const slash = file.path.lastIndexOf("/");
      return <li key={file.path} className="crew-turn-file">
        <FileText size={14} aria-hidden className="text-muted" />
        <button type="button" className="crew-turn-file-name" title={file.path} onClick={() => openFilePane(conversationId, file.path)}>
          {slash >= 0 && <span className="text-muted">{file.path.slice(0, slash + 1)}</span>}{file.path.slice(slash + 1)}
        </button>
        <span className="crew-card-meta">{file.status === "new" ? t("chatui.files.new") : t("chatui.files.changed")}{file.size !== null ? ` · ${fileSize(file.size)}` : ""}</span>
        <span className="crew-turn-file-actions">
          <button type="button" className="crew-card-link" aria-label={t("chatui.files.openPath", { path: file.path })} onClick={() => openFilePane(conversationId, file.path)}>{t("chatui.files.open")}</button>
          <button type="button" className="crew-card-link" aria-label={t("chatui.files.showPath", { path: file.path })}
            onClick={() => { setProblem(""); window.desktop.reveal(conversationId, file.path).catch((error: Error) => setProblem(error.message)); }}>{t("crew.preview.showInFolder")}</button>
        </span>
      </li>;
    })}</ul>
    {files.length > SHOWN && <button type="button" className="crew-card-link" onClick={() => setAll(!all)}>{all ? t("chatui.files.fewer") : t("chatui.files.all", { count: files.length })}</button>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </Card>;
}
