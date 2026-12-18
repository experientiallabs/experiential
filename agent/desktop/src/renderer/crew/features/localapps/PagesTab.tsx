import { useState } from "react";
import { FileCode2 } from "lucide-react";
import type { CrewChat, Turn } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { SavedAppsGrid, UndoToast } from "./SavedApps.js";
import { api, messageOf, openLocalApps, reloadApps, useSavedApps } from "./store.js";

/** HTML files of the chat's folder, from the newest file list a run reported. */
export function htmlFilesOf(turns: Turn[]): string[] {
  const files = turns.flatMap((turn) => turn.events).findLast((event) => event.type === "files");
  return files?.type === "files" ? files.files.map((file) => file.path).filter((path) => /\.html?$/i.test(path)) : [];
}

/** A chat's Pages tab: the pages its bots built, each previewed beside the chat or saved as an app, and its saved apps. */
export function PagesTab({ chat, view }: { chat: CrewChat; view: CrewView }) {
  const pages = htmlFilesOf(view.turns);
  const { list } = useSavedApps();
  const [busy, setBusy] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  const conversationId = view.conversationId;
  const saved = list.filter((app) => app.conversationId === conversationId);
  async function save(path: string) {
    setBusy(path); setProblem("");
    try { const app = await api.save(chat, path); await reloadApps(); openLocalApps({ kind: "app", id: app.id }); }
    catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(null); }
  }
  return <>
    <section aria-label="Pages">
      <h3>Pages</h3>
      {pages.length ? pages.map((path) => <div key={path} className="localapp-page">
        <button type="button" className="file-item min-w-0 flex-1" title={`Preview ${path}`} onClick={() => openLocalApps({ kind: "preview", chat, path })}>
          <FileCode2 size={14} className="shrink-0 text-muted" /><span className="truncate">{path}</span>
        </button>
        <button type="button" className="button" disabled={busy !== null} aria-label={`Save ${path} as app`} onClick={() => void save(path)}>{busy === path ? "Saving..." : "Save as app"}</button>
      </div>) : <p className="text-xs leading-5 text-muted">Pages the bot builds appear here.</p>}
      {problem && <p role="alert" className="mt-2 text-xs text-danger">{problem}</p>}
    </section>
    {saved.length > 0 && <section aria-label="Saved from this chat"><h3>Saved apps</h3><SavedAppsGrid view={view} apps={saved} /></section>}
    <UndoToast />
  </>;
}
