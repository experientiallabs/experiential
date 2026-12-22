import { useEffect, useState } from "react";
import type { CrewChat } from "../../../../shared.js";
import type { FilesApi, FilesChatFile } from "../../../../main/crew-features/files-types.js";
import { Button } from "../../../ui/index.js";
import { t, useT } from "../../locales/use-locale.js";
import { sidePanes } from "../../slots/side-panes.js";
import type { CrewView, SidePaneProps } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import type { CommentTarget } from "../../features/files/Comments.js";
import { PreviewPane } from "../../features/files/PreviewPane.js";
import { FILE_PANE, type FilePanePayload } from "./turn-files.js";

const files = crewFeature<FilesApi>("files");
const problemOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
const nameOf = (path: string) => path.slice(Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\")) + 1);
const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}`;

/** Where a comment's Send goes: the chat the file was named in. */
function targetOf(view: CrewView, chat: CrewChat, path: string): CommentTarget | null {
  const roster = view.roster;
  const record = chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.channels.find((channel) => channel.id === chat.id);
  return record ? { chat, name: record.name, place: path } : null;
}

/** A file outside the chat's folder: where it is, and Open, Show in folder and Save this file (never for keys and credentials). */
function OutsideFile({ conversationId, file, report }: { conversationId: string; file: Extract<FilesChatFile, { kind: "outside" }>; report(problem: string): void }) {
  const t = useT();
  const [notice, setNotice] = useState<string | null>(null);
  const act = (action: "open" | "reveal" | "save") => void files.outside(conversationId, file.path, action).then((saved) => {
    if (saved) setNotice(t("knowledge.files.savedTo", { path: saved }));
  }, (error) => report(problemOf(error)));
  return <section className="files-outside" aria-label={t("chatui.outside.label")}>
    <p className="files-meta">{t("chatui.outside.where")}</p>
    <code className="files-outside-path">{file.path}</code>
    {file.refused ? <p role="note" className="files-note">{t("chatui.outside.refused")}</p>
      : !file.exists ? <p className="files-note">{t("chatui.outside.missing")}</p>
      : <div className="files-actions files-actions-start">
        <Button size="sm" onClick={() => act("open")}>{t("knowledge.files.open")}</Button>
        <Button size="sm" onClick={() => act("reveal")}>{t("knowledge.files.reveal")}</Button>
        <Button size="sm" onClick={() => act("save")}>{t("chatui.outside.save")}</Button>
      </div>}
    {notice && <p role="status" className="files-status">{notice}</p>}
  </section>;
}

/** A file a reply named: the Files viewer when it is in the chat's folder, the path panel when it is not. */
function ChatFile({ props }: { props: SidePaneProps }) {
  const t = useT();
  const { path } = props.payload as FilePanePayload;
  const [file, setFile] = useState<FilesChatFile | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    let current = true;
    setFile(null); setProblem(null);
    files.chatFile(props.conversationId, props.chat, path).then((found) => { if (current) setFile(found); }, (error) => { if (current) setProblem(problemOf(error)); });
    return () => { current = false; };
  }, [props.conversationId, path]);
  const report = (text: string) => props.view.report(text);
  if (problem) return <p role="alert" className="files-note crew-file-pane-body">{problem}</p>;
  if (!file) return <p className="files-note crew-file-pane-body">{t("crew.preview.loading")}</p>;
  if (file.kind === "outside") return <div className="crew-file-pane-body"><OutsideFile conversationId={props.conversationId} file={file} report={report} /></div>;
  return <PreviewPane key={`${file.root}/${file.path}`} root={file.root} path={file.path} entry={undefined} embedded
    target={targetOf(props.view, props.chat, file.path)} chatKey={chatKey} report={report} />;
}

// A file a chat names (a file link in a reply, a changed file, a file of the bot's Library), beside
// the chat with the same viewers as the Files page: one per conversation, remembered when the person comes back.
sidePanes.register({
  id: FILE_PANE,
  title: ({ payload }) => nameOf((payload as FilePanePayload).path),
  closeLabel: () => t("crew.preview.close"),
  render: (props) => <ChatFile key={`${props.conversationId}:${(props.payload as FilePanePayload).path}`} props={props} />,
});
