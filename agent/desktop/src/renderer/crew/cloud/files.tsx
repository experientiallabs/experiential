/**
 * A cloud session's Files: browse its workspace, open a file (text or a picture, checked against
 * its sha256 in the host), and download it. Reading files wakes a sleeping machine (billed), so
 * nothing loads until the person opens this view; a tool's file path opens it at that file.
 */
import { useEffect, useState, useSyncExternalStore } from "react";
import { ArrowLeft, Check, Download, File, Folder } from "lucide-react";
import type { CloudFileEntry, CloudFileList, CloudFilePreview } from "../../../cloud-types.js";
import { IconButton } from "../../ui/index.js";
import { formatSize } from "../features/files/format.js";
import { currentLocale, useT } from "../locales/use-locale.js";
import { ProblemLine } from "./parts.js";
import { cloudCall, CloudError, rememberAgent } from "./store.js";

/** A request to show a session's Files, at a file when `path` is set (a tool's path in the transcript). */
export interface FilesRequest { agentId: string; path: string | null; at: number }
let request: FilesRequest | null = null;
const listeners = new Set<() => void>();
/** Opens a session's Files; `path` is a workspace path (see `workspacePath`). */
export function openCloudFiles(agentId: string, path: string | null = null): void {
  request = { agentId, path, at: Date.now() };
  for (const listener of listeners) listener();
}
const handled = new Set<number>();
/** Takes a request once: the view that shows it marks it, so a later mount never reopens it. */
export function takeFilesRequest(value: FilesRequest | null, agentId: string): FilesRequest | null {
  if (!value || value.agentId !== agentId || handled.has(value.at)) return null;
  handled.add(value.at);
  return value;
}
export function useFilesRequest(): FilesRequest | null {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => request);
}

const parentOf = (path: string) => path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
const nameOf = (path: string) => path.split("/").pop() || path;
/** "34 B", "1.2 KB": the same words as every other file size in the app. */
const sizeText = formatSize;
const when = (ms: number) => new Intl.DateTimeFormat(currentLocale(), { dateStyle: "medium", timeStyle: "short" }).format(ms);

export function CloudFiles({ agentId, initialPath = null }: { agentId: string; initialPath?: string | null }) {
  const t = useT();
  const [dir, setDir] = useState(() => initialPath ? parentOf(initialPath) : "");
  const [list, setList] = useState<CloudFileList | null>(null);
  const [problem, setProblem] = useState<CloudError | null>(null);
  const [file, setFile] = useState<string | null>(initialPath);
  const [preview, setPreview] = useState<CloudFilePreview | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  // Where the last download went: one quiet line under the files, with a way to it.
  const [savedTo, setSavedTo] = useState<string | null>(null);
  const savedLine = savedTo && <p className="cloud-files-saved" role="status">
    <span className="min-w-0 truncate" title={savedTo}>{t("knowledge.files.savedTo", { path: savedTo })}</span>
    <button type="button" className="cloud-crumb" onClick={() => void window.desktop.cloud.revealSaved(savedTo)}>{t("crew.preview.showInFolder")}</button>
  </p>;
  const [attempt, setAttempt] = useState(0);
  useEffect(() => { setDir(initialPath ? parentOf(initialPath) : ""); setFile(initialPath); }, [initialPath]);
  useEffect(() => {
    let current = true;
    setList(null); setProblem(null);
    cloudCall(window.desktop.cloud.files(agentId, dir)).then((value) => {
      if (!current) return;
      setList(value);
      // The request woke the machine: read the agent again so its state word follows.
      void cloudCall(window.desktop.cloud.get(agentId)).then(rememberAgent, () => {});
    }, (error: CloudError) => { if (current) setProblem(error); });
    return () => { current = false; };
  }, [agentId, dir, attempt]);
  useEffect(() => {
    if (!file) { setPreview(null); return; }
    let current = true;
    setPreview(null); setProblem(null); setSaved(null);
    cloudCall(window.desktop.cloud.openFile(agentId, file)).then((value) => { if (current) setPreview(value); }, (error: CloudError) => { if (current) setProblem(error); });
    return () => { current = false; };
  }, [agentId, file, attempt]);
  async function download(path: string) {
    setProblem(null);
    try {
      const target = await cloudCall(window.desktop.cloud.saveFile(agentId, path));
      if (target) { setSaved(path); setSavedTo(target); }
    }
    catch (error) { setProblem(error as CloudError); }
  }
  const crumbs = dir ? dir.split("/") : [];
  const retry = () => setAttempt((value) => value + 1);
  if (file) return <div className="cloud-files" data-testid="cloud-files" data-file={file}>
    <div className="cloud-files-bar">
      <IconButton size={28} label={t("cloud.files.back")} onClick={() => setFile(null)} icon={<ArrowLeft size={15} aria-hidden="true" />} />
      <span className="min-w-0 flex-1 truncate text-[13px] font-medium" title={file}>{nameOf(file)}</span>
      <IconButton size={28} label={t("cloud.files.download", { name: nameOf(file) })} disabled={!preview} onClick={() => void download(file)}
        icon={saved === file ? <Check size={15} aria-hidden="true" /> : <Download size={15} aria-hidden="true" />} />
    </div>
    {problem && <ProblemLine error={problem} dismiss={() => setProblem(null)} retry={retry} />}
    <div className="cloud-files-body" data-testid="cloud-file-preview">
      {!preview ? !problem && <p className="text-xs text-muted" role="status">{t("cloud.files.loading")}</p>
        : preview.image ? <img className="mx-auto max-w-full" src={preview.image} alt={preview.name} />
        : preview.text !== undefined ? <pre className="whitespace-pre-wrap break-words text-xs leading-5">{preview.text}</pre>
        : <p className="text-xs text-muted" title={preview.contentType}>{sizeText(preview.size)}</p>}
    </div>
    {savedLine}
  </div>;
  return <div className="cloud-files" data-testid="cloud-files">
    <nav className="cloud-files-bar" aria-label={t("cloud.files.where")}>
      <button type="button" className="cloud-crumb" aria-current={dir === "" ? "page" : undefined} onClick={() => setDir("")}>{t("cloud.files.root")}</button>
      {crumbs.map((part, index) => { const path = crumbs.slice(0, index + 1).join("/");
        return <span key={path} className="contents"><span aria-hidden="true" className="text-line-strong">/</span>
          <button type="button" className="cloud-crumb" aria-current={path === dir ? "page" : undefined} onClick={() => setDir(path)}>{part}</button></span>; })}
    </nav>
    {problem && <ProblemLine error={problem} dismiss={() => setProblem(null)} retry={retry} />}
    <div className="cloud-files-body">
      {!list ? !problem && <p className="text-xs text-muted" role="status">{t("cloud.files.loading")}</p>
        : !list.entries.length ? <p className="text-xs text-muted">{t("cloud.files.empty")}</p>
        : <ul aria-label={t("cloud.files.list")} title={list.truncated ? t("cloud.files.truncated") : undefined}>
          {list.entries.map((entry: CloudFileEntry) => <li key={entry.path} className="cloud-file-row" data-entry={entry.path}>
            <button type="button" className="cloud-file-open" title={when(entry.mtimeMs)} disabled={entry.type !== "file" && entry.type !== "dir"}
              onClick={() => entry.type === "dir" ? setDir(entry.path) : setFile(entry.path)}>
              {entry.type === "dir" ? <Folder size={14} aria-hidden="true" /> : <File size={14} aria-hidden="true" />}
              <span className="min-w-0 flex-1 truncate">{nameOf(entry.path)}</span>
              {entry.type === "file" && <span className="cloud-file-size">{sizeText(entry.size)}</span>}
            </button>
            {entry.type === "file" && <IconButton size={24} className="cloud-file-download" label={t("cloud.files.download", { name: nameOf(entry.path) })}
              onClick={() => void download(entry.path)} icon={saved === entry.path ? <Check size={13} aria-hidden="true" /> : <Download size={13} aria-hidden="true" />} />}
          </li>)}
        </ul>}
    </div>
    {savedLine}
  </div>;
}
