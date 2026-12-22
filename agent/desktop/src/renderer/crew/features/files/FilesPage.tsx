import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { FolderOpen } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import type { FilesActivity, FilesApi, FilesEntry, FilesLibraryGroup, FilesListing, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import { BotAvatar, ChannelAvatar } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import type { CommentTarget } from "./Comments.js";
import { GroupedList, TeamList, type ListGroup } from "./FileList.js";
import { describeActivity, formatWhen } from "./format.js";
import { PreviewPane } from "./PreviewPane.js";
import { FilesScope, useFilesScope } from "./FilesScope.js";
import { filesPage, useFilesPage, type FilesPlace } from "./state.js";
import { useT } from "../../locales/use-locale.js";
import { EmptyState, IconButton, Select } from "../../../ui/index.js";
import { PageShell } from "../../workspace/PageShell.js";

const api = crewFeature<FilesApi>("files");
export const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}`;

type Loaded = { kind: "team"; listing: FilesListing } | { kind: "groups"; groups: ListGroup[] } | { kind: "activity"; entries: FilesActivity[] };

/** The Files page: folders on the left, the folder's files, and the open file's preview. */
export function FilesPage({ view }: { view: CrewView }) {
  const t = useT();
  const { place } = useFilesPage();
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const request = useRef(0);
  const { roster } = view;

  const load = useCallback(async () => {
    const current = ++request.current;
    try {
      let next: Loaded;
      if (place.root === "activity") next = { kind: "activity", entries: await api.activity(null) };
      else if (place.root === "bots") {
        const bots = roster.bots.filter((bot) => !place.only || bot.id === place.only);
        const listings = await Promise.all(bots.map((bot) => api.list(`bot:${bot.id}`).catch(() => null)));
        next = { kind: "groups", groups: bots.flatMap((bot, index) => listings[index] ? [{ root: listings[index].root, label: bot.name, files: listings[index].files }] : []) };
      }
      else if (place.root === "team") next = { kind: "team", listing: await api.list("team") };
      else if (place.root.startsWith("bot:")) {
        const groups: FilesLibraryGroup[] = await api.library(place.root.slice(4));
        next = { kind: "groups", groups: groups.map((group) => ({ ...group, label: groups.length > 1 ? group.label : null })) };
      } else {
        const listing = await api.list(place.root);
        next = { kind: "groups", groups: [{ root: listing.root, label: null, files: listing.files }] };
      }
      if (current === request.current) { setLoaded(next); setProblem(null); }
    } catch (error) { if (current === request.current) { setLoaded(null); setProblem((error as Error).message); } }
  }, [place.root, place.root === "bots" ? place.only : null, roster.bots]);
  useEffect(() => { setLoaded(null); void load(); }, [load]);
  useCrewFeatureEvent("files", "changed", () => void load());

  const go = (next: FilesPlace) => filesPage.go(next);
  const select = (root: FilesRootKey, path: string) => go(place.root === "bots" ? { ...place, fileRoot: root, path } : { root, folder: place.folder, path });
  const openPath = place.root === "activity" ? null : place.path;
  const openRoot = place.root === "activity" ? null : place.root === "bots" ? place.fileRoot : place.root;
  const entry: FilesEntry | undefined = !openRoot || !openPath || !loaded ? undefined
    : loaded.kind === "team" ? loaded.listing.files.find((file) => file.path === openPath)
    : loaded.kind === "groups" ? loaded.groups.find((group) => group.root === openRoot)?.files.find((file) => file.path === openPath) : undefined;

  /** Where Send to goes for a file: its bot or channel, or the open chat for team files. */
  function targetFor(root: FilesRootKey): CommentTarget | null {
    if (root === "team") {
      const chat = view.selected;
      const record = chat && (chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.channels.find((channel) => channel.id === chat.id));
      return chat && record ? { chat, name: record.name, place: t("knowledge.files.teamFilePlace", { path: openPath ?? "" }) } : null;
    }
    const [kind, id] = root.split(":") as ["bot" | "channel", string];
    const record = kind === "bot" ? roster.bots.find((bot) => bot.id === id) : roster.channels.find((channel) => channel.id === id);
    return record ? { chat: { kind, id }, name: record.name, place: openPath ?? "" } : null;
  }
  const navItem = (key: FilesPlace["root"], label: string, avatar?: ReactNode) =>
    <button key={key} type="button" className="files-nav-item" aria-current={place.root === key ? "page" : undefined}
      onClick={() => filesPage.open(key)}>
      {avatar}<span className="truncate">{label}</span>
    </button>;
  const scope = useFilesScope(place.folder, (folder) => go({ root: "team", folder, path: null }), view.report);
  const heading = place.root === "activity" ? t("knowledge.files.activity") : place.root === "bots" ? t("files.everyBot") : place.root === "team" ? t("knowledge.files.team")
    : roster.bots.find((bot) => `bot:${bot.id}` === place.root)?.name ?? roster.channels.find((channel) => `channel:${channel.id}` === place.root)?.name ?? t("knowledge.files.files");

  // Folders only: the team's, what changed, and the folders of the chat open in the sidebar (a channel's with its
  // members') or the one this page was opened on. The sidebar already lists every bot and channel; no roster here.
  const open = view.selected;
  const channel = open?.kind === "channel" ? roster.channels.find((entry) => entry.id === open.id) : undefined;
  const members = channel ? [channel.leadId, ...channel.memberIds] : [];
  const chatFolders = [...new Set([open ? `${open.kind}:${open.id}` : null, ...members.map((id) => `bot:${id}`), place.root.startsWith("bot:") || place.root.startsWith("channel:") ? place.root : null])]
    .filter((key): key is `bot:${string}` | `channel:${string}` => !!key);
  return <PageShell title={t("knowledge.files.files")} label={t("knowledge.files.page")} width="full" scroll={false} bodyClassName="files-frame" close={() => filesPage.close()}>
    <div className="files-page-body" data-preview={openPath ? "" : undefined}>
      <nav className="files-nav" aria-label={t("knowledge.files.folders")}>
        {navItem("team", t("knowledge.files.team"))}
        {navItem("activity", t("knowledge.files.activity"))}
        {roster.bots.length > 1 && navItem("bots", t("files.everyBot"))}
        {chatFolders.map((key) => {
          const bot = key.startsWith("bot:") ? roster.bots.find((entry) => `bot:${entry.id}` === key) : undefined;
          const channel = key.startsWith("channel:") ? roster.channels.find((entry) => `channel:${entry.id}` === key) : undefined;
          return bot ? navItem(key, bot.name, <BotAvatar bot={bot} size={20} />) : channel ? navItem(key, channel.name, <ChannelAvatar size={20} />) : null;
        })}
      </nav>
      <section className="files-list" aria-label={heading}>
        {place.root !== "team" && <div className="files-toolbar">
          <h3 className="files-list-title">{heading}</h3>
          {place.root === "bots" && <Select className="files-scope" label={t("files.showLibraryOf")} value={place.only ?? ""}
            onChange={(value) => go({ ...place, only: value || null, fileRoot: null, path: null })}
            options={[{ value: "", label: t("files.everyBot") }, ...roster.bots.map((bot) => ({ value: bot.id, label: bot.name }))]} />}
          {place.root !== "activity" && place.root !== "bots" && <IconButton label={t("knowledge.files.showFolder")} title={t("knowledge.files.reveal")} icon={<FolderOpen size={16} />}
            onClick={() => void api.reveal(place.root as FilesRootKey, null).catch((error: Error) => view.report(error.message))} />}
        </div>}
        {problem ? <p role="alert" className="files-empty">{problem}</p>
          : !loaded ? <p className="files-empty">{t("knowledge.loading")}</p>
          : loaded.kind === "team" ? <TeamList files={loaded.listing.files} folders={loaded.listing.folders} folder={place.folder} selected={openRoot === "team" ? openPath : null}
            goFolder={(folder) => go({ root: "team", folder, path: null })} open={(path) => select("team", path)} report={view.report} changed={() => void load()}
            scope={<FilesScope scope={scope} />} emptyText={scope.emptyText} limit={loaded.listing.limit} />
          : loaded.kind === "groups" ? <div className="files-list-body"><GroupedList groups={loaded.groups} selected={{ root: openRoot ?? "team", path: openPath }}
            open={select} empty={t(place.root.startsWith("bot:") || place.root === "bots" ? "knowledge.files.botEmpty" : "knowledge.files.channelEmpty")} /></div>
          : <ol className="files-activity">
            {loaded.entries.length ? loaded.entries.map((item) => <li key={item.id}>
              <button type="button" disabled={item.action === "deleted" || item.action === "folder"} onClick={() => filesPage.open(item.root, item.path, item.root === "team" && item.path.includes("/") ? item.path.slice(0, item.path.lastIndexOf("/")) : "")}>
                <span>{describeActivity(item)}</span>
                <span className="files-meta">{item.root === "team" ? t("knowledge.files.team") : roster.bots.find((bot) => `bot:${bot.id}` === item.root)?.name ?? roster.channels.find((channel) => `channel:${channel.id}` === item.root)?.name ?? ""} · {formatWhen(item.at)}</span>
              </button>
            </li>) : <li className="files-empty"><EmptyState>{t("knowledge.files.activityEmpty")}</EmptyState></li>}
          </ol>}
      </section>
      {openRoot && openPath && <PreviewPane key={`${openRoot}/${openPath}`} root={openRoot} path={openPath} entry={entry} target={targetFor(openRoot)} chatKey={chatKey}
        close={() => go(place.root === "bots" ? { ...place, path: null, fileRoot: null } : { ...place, path: null } as FilesPlace)} report={view.report} />}
    </div>
  </PageShell>;
}
