import { useEffect, useState } from "react";
import { Download, FolderOpen } from "lucide-react";
import type { FilePreview } from "../../../../shared.js";
import { t, useT } from "../../locales/use-locale.js";
import { sidePanes } from "../../slots/side-panes.js";
import type { SidePaneProps } from "../../slots/types.js";
import { requestChat } from "../commands-bus.js";
import { cardsApi } from "./pending.js";
import { isTablePath, parseTable } from "./table.js";
import { FILE_PANE, type FilePanePayload } from "./turn-files.js";

const ROWS_SHOWN = 1000;
const problemOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
const nameOf = (path: string) => path.slice(path.lastIndexOf("/") + 1);

function Table({ text, path }: { text: string; path: string }) {
  const t = useT();
  const table = parseTable(text, /\.tsv$/i.test(path) ? "\t" : ",");
  if ("tooLarge" in table) return <p className="text-sm text-muted">{t("chatui.table.tooLarge", { reason: table.tooLarge })}</p>;
  const [head, ...body] = table.rows;
  const shown = body.slice(0, ROWS_SHOWN);
  return <>
    <table className="crew-file-table">
      {head && <thead><tr>{Array.from({ length: table.columns }, (_, index) => <th key={index} scope="col">{head[index] ?? ""}</th>)}</tr></thead>}
      <tbody>{shown.map((row, rowIndex) => <tr key={rowIndex}>{Array.from({ length: table.columns }, (_, index) => <td key={index}>{row[index] ?? ""}</td>)}</tr>)}</tbody>
    </table>
    {body.length > shown.length && <p className="crew-card-meta mt-2">{t("filePane.rows", { shown: shown.length.toLocaleString(), total: body.length.toLocaleString() })}</p>}
  </>;
}

/** One file of the chat's folder: a picture, a table or its text. */
export function FileBody({ conversationId, path }: { conversationId: string; path: string }) {
  const t = useT();
  const [file, setFile] = useState<FilePreview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    let current = true;
    setFile(null); setProblem(null);
    window.desktop.preview(conversationId, path).then((read) => { if (current) setFile(read); }, (error: Error) => { if (current) setProblem(problemOf(error)); });
    return () => { current = false; };
  }, [conversationId, path]);
  return <div className="crew-file-pane-body">
    {problem ? <p role="alert" className="text-sm text-muted">{problem}</p>
      : !file ? <p className="text-sm text-muted">{t("crew.preview.loading")}</p>
      : file.image ? <img className="mx-auto max-w-full" src={file.image} alt={nameOf(path)} />
      : file.text !== undefined && isTablePath(path) ? <Table text={file.text} path={path} />
      : <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-6">{file.text}</pre>}
    {file?.truncated && <p className="crew-card-meta mt-2">{t("filePane.truncated")}</p>}
  </div>;
}

async function saveCopy({ conversationId, payload, view }: SidePaneProps) {
  const { path } = payload as FilePanePayload;
  try {
    const saved = await cardsApi.saveFileCopy(conversationId, path);
    if (saved) requestChat({ type: "toast", conversationId, text: t("filePane.saved", { path: saved }) });
  } catch (error) { view.report(t("filePane.saveFailed", { problem: problemOf(error) })); }
}

// A file of the chat's own folder (a file link in a reply, a changed file, a file of the bot's
// Library), beside the chat: one per conversation, remembered when the person comes back.
sidePanes.register({
  id: FILE_PANE,
  title: ({ payload }) => nameOf((payload as FilePanePayload).path),
  closeLabel: () => t("crew.preview.close"),
  actions: (props) => <>
    <button type="button" className="icon-button" aria-label={t("filePane.saveCopy")} title={t("filePane.saveCopy")} onClick={() => void saveCopy(props)}><Download size={15} /></button>
    <button type="button" className="icon-button" aria-label={t("crew.preview.showInFolder")} title={t("crew.preview.showInFolder")}
      onClick={() => window.desktop.reveal(props.conversationId, (props.payload as FilePanePayload).path).catch((error: Error) => props.view.report(problemOf(error)))}><FolderOpen size={15} /></button>
  </>,
  render: ({ conversationId, payload }) => <FileBody key={`${conversationId}:${(payload as FilePanePayload).path}`} conversationId={conversationId} path={(payload as FilePanePayload).path} />,
});
