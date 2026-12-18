import { useState } from "react";
import { FileCode2 } from "lucide-react";
import type { CrewChat, Turn } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { SavedAppsGrid } from "./SavedApps.js";
import { Button, EmptyState } from "../../../ui/index.js";
import { api, messageOf, openLocalApps, reloadApps, useSavedApps } from "./store.js";
import { useT } from "../../locales/use-locale.js";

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
  const t = useT();
  const conversationId = view.conversationId;
  const saved = list.filter((app) => app.conversationId === conversationId);
  async function save(path: string) {
    setBusy(path); setProblem("");
    try { const app = await api.save(chat, path); await reloadApps(); openLocalApps({ kind: "app", id: app.id }); }
    catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(null); }
  }
  return <div className="flex flex-col gap-6">
    <section aria-label={t("voice.apps.pages")}>
      <h3>{t("voice.apps.pages")}</h3>
      {pages.length ? pages.map((path) => <div key={path} className="localapp-page">
        <button type="button" className="file-item min-w-0 flex-1" title={t("voice.apps.previewPath", { path })} onClick={() => openLocalApps({ kind: "preview", chat, path })}>
          <FileCode2 size={14} className="shrink-0 text-muted" /><span className="truncate">{path}</span>
        </button>
        <Button size="sm" disabled={busy !== null} aria-label={t("voice.apps.savePath", { path })} onClick={() => void save(path)}>{busy === path ? t("voice.apps.saving") : t("voice.common.saveAsApp")}</Button>
      </div>) : <EmptyState>{t("voice.apps.pagesEmpty")}</EmptyState>}
      {problem && <p role="alert" className="mt-2 text-xs text-danger">{problem}</p>}
    </section>
    {saved.length > 0 && <section aria-label={t("voice.apps.savedHere")}><h3>{t("voice.apps.saved")}</h3><SavedAppsGrid view={view} apps={saved} /></section>}
  </div>;
}
