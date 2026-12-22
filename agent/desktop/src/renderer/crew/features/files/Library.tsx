import { useCallback, useEffect, useState, type ReactNode } from "react";
import type { CrewBot, CrewChat } from "../../../../shared.js";
import type { LocalAppCard, LocalAppsApi } from "../../../../main/crew-features/localapps.js";
import { revealWhenShown } from "../../chat/commands-bus.js";
import { threadChat } from "../../bot-panel/model.js";
import { voiceApi } from "../voice/api.js";
import { useMediaUrl } from "../voice/media-store.js";
import type { FilesApi, FilesBotExtension, FilesEntry, FilesLibraryGroup, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, extensionOf, useCrewFeatureEvent } from "../../view.js";
import { useT } from "../../locales/use-locale.js";
import { EmptyState, Switch } from "../../../ui/index.js";
import { formatWhen, notSharedHint, rowMeta } from "./format.js";
import { WorkingFolder } from "./WorkingFolder.js";
import { ChangedHere } from "./ChangedHere.js";
import { filesPage } from "./state.js";
import { openFileBeside } from "../knowledge-slots/panes.js";
import { openEveryLibrary } from "./every-library-state.js";

const api = crewFeature<FilesApi>("files");
const appsApi = crewFeature<LocalAppsApi>("localapps");
const SHOWN = 20;

const IMAGE = /\.(png|jpe?g|gif|webp)$/i;

/** A picture of the bot's own folder as a small thumbnail beside its row. */
function Thumb({ conversationId, path }: { conversationId: string | null; path: string }) {
  const { url } = useMediaUrl(conversationId, path);
  return url ? <img className="files-lib-thumb" src={url} alt="" /> : <span className="files-lib-thumb" aria-hidden="true" />;
}

function Group({ group, single, open, conversationId }: { group: FilesLibraryGroup; single: boolean; open(path: string): void; conversationId: string | null }) {
  const t = useT();
  const [all, setAll] = useState(false);
  return <section className="files-lib-group" aria-label={group.label}>
    {!single && <h4>{group.label}</h4>}
    {(all ? group.files : group.files.slice(0, SHOWN)).map((file: FilesEntry) => <button key={file.path} type="button" className="files-lib-row" data-thumb={conversationId && IMAGE.test(file.path) ? "" : undefined} title={file.path}
      onClick={() => open(file.path)}>
      {conversationId && IMAGE.test(file.path) && <Thumb conversationId={conversationId} path={file.path} />}
      <span className="files-lib-text"><span className="truncate">{file.path}</span>
      <span className="files-meta truncate" title={file.shared === false ? notSharedHint() : undefined}>{rowMeta(file)}</span></span>
    </button>)}
    {!all && group.files.length > SHOWN && <button type="button" className="files-more" onClick={() => setAll(true)}>{t("knowledge.showAll", { count: group.files.length })}</button>}
  </section>;
}

type Page = { id: string; title: string; conversationId: string; at: number };

/** A group of things the bot made (Pages, Apps): newest first, 20 then Show all; each row's one action. */
function MadeGroup({ label, items }: { label: string; items: { key: string; name: string; meta: string; action: string; run(): void }[] }) {
  const t = useT();
  const [all, setAll] = useState(false);
  return <section className="files-lib-group" aria-label={label}>
    <h4>{label}</h4>
    {(all ? items : items.slice(0, SHOWN)).map((item) => <button key={item.key} type="button" className="files-lib-row" title={item.action} aria-label={`${item.name}, ${item.action}`} onClick={item.run}>
      <span className="files-lib-text"><span className="truncate">{item.name}</span><span className="files-meta truncate">{item.meta} · {item.action}</span></span>
    </button>)}
    {!all && items.length > SHOWN && <button type="button" className="files-more" onClick={() => setAll(true)}>{t("knowledge.showAll", { count: items.length })}</button>}
  </section>;
}

/** Opens the conversation a page was shown in and flashes the message that shows it. */
function showInChat(view: CrewView, bot: CrewBot, page: Page) {
  const chat: CrewChat = page.conversationId === bot.conversationId ? { kind: "bot", id: bot.id } : threadChat(bot, page.conversationId);
  revealWhenShown(page.conversationId, `widget:${page.id}`);
  if (view.conversationId !== page.conversationId) view.select(chat);
}

/** What a bot's library holds: its files by place, the pages it showed and the apps saved from it; reloaded when files change or a reply ends. */
export function useBotLibrary(bot: CrewBot, view: CrewView) {
  const [groups, setGroups] = useState<FilesLibraryGroup[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const load = useCallback(() => {
    void api.library(bot.id).then((next) => { setGroups(next); setProblem(null); }, (error: Error) => setProblem(error.message));
  }, [bot.id]);
  useEffect(load, [load]);
  useCrewFeatureEvent("files", "changed", load);
  // A finished reply may have written files.
  const working = view.activity({ kind: "bot", id: bot.id }).working;
  useEffect(() => { if (!working) load(); }, [working, load]);
  const [pages, setPages] = useState<Page[]>([]);
  const [apps, setApps] = useState<LocalAppCard[]>([]);
  const loadMade = useCallback(() => {
    void voiceApi.pages(bot.id).then(setPages, () => setPages([]));
    void appsApi.list().then((list) => setApps(list.filter((app) => app.chat.kind === "bot" && app.chat.id === bot.id).sort((a, b) => b.updatedAt - a.updatedAt)), () => setApps([]));
  }, [bot.id]);
  useEffect(loadMade, [loadMade, working]);
  return { groups, problem, pages, apps, working };
}

/**
 * A bot's Pages, Apps and Files groups. `opened` runs before a row acts (the every-bot dialog
 * closes first); `filesHead` is what sits above the files (the panel's Files heading).
 */
export function BotLibraryLists({ bot, view, library, opened, filesHead }: { bot: CrewBot; view: CrewView; library: ReturnType<typeof useBotLibrary>; opened?(): void; filesHead?: ReactNode }) {
  const t = useT();
  const { groups, problem, pages, apps } = library;
  const root: FilesRootKey = `bot:${bot.id}`;
  const shown = groups?.filter((group) => group.files.length) ?? [];
  return <>
    {pages.length > 0 && <MadeGroup label={t("files.library.pages")} items={pages.map((page) => ({ key: page.id, name: page.title, meta: formatWhen(page.at),
      action: t("files.library.showInChat"), run: () => { opened?.(); showInChat(view, bot, page); } }))} />}
    {apps.length > 0 && <MadeGroup label={t("files.library.apps")} items={apps.map((app) => ({ key: app.id, name: app.name, meta: formatWhen(app.updatedAt),
      action: t("files.library.openApp"), run: () => { opened?.(); void appsApi.open(app.id).catch((error: Error) => view.report(error.message)); } }))} />}
    {filesHead}
    {problem ? <p role="alert" className="files-meta">{problem}</p>
      : !groups ? <p className="files-meta">{t("knowledge.loading")}</p>
      : !shown.length ? <EmptyState>{t("knowledge.files.libraryEmpty", { bot: bot.name })}</EmptyState>
      : shown.map((group) => <Group key={group.root} group={group} single={shown.length === 1 && group.root === root} conversationId={group.root === root ? bot.conversationId : null}
        open={(path) => {
          opened?.();
          // Beside the chat when one is open (the file stays next to the conversation); otherwise the Files page.
          if (view.conversationId) openFileBeside(view.conversationId, { root: group.root, path });
          else filesPage.open(group.root, path, group.root === "team" && path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "");
        }} />)}
  </>;
}

/** A bot's Library in the profile panel: its folder, what it made (pages, apps) and what it changed in channels and team files. A channel's files open on the Files page. */
export function Library({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const library = useBotLibrary(bot, view);
  const root: FilesRootKey = `bot:${bot.id}`;
  const canEdit = extensionOf<FilesBotExtension>(bot, "files")?.canEditTeamFiles === true;
  return <div className="files-library">
    <WorkingFolder chat={{ kind: "bot", id: bot.id }} view={view} working={library.working} />
    <label className="files-switch">
      <span><strong>{t("knowledge.files.canEdit")}</strong><span className="files-meta">{t(canEdit ? "knowledge.files.canEditOn" : "knowledge.files.canEditOff")}</span></span>
      <Switch checked={canEdit} onChange={(event) => void api.setCanEditTeam(bot.id, event.target.checked)
        .then(() => view.refresh()).catch((error: Error) => view.report(error.message))} />
    </label>
    <ChangedHere bot={bot} view={view} />
    <BotLibraryLists bot={bot} view={view} library={library} filesHead={<div className="files-lib-head">
      <h3>{t("crew.profile.files")}</h3>
      <button type="button" className="files-link" onClick={() => filesPage.open(root)}>{t("knowledge.files.openInFiles")}</button>
      {view.roster.bots.length > 1 && <button type="button" className="files-link" onClick={() => openEveryLibrary()}>{t("shell2.library.every")}</button>}
    </div>} />
  </div>;
}
