import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { ArrowLeft, FolderOpen } from "lucide-react";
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
import { Button, EmptyState, IconButton } from "../../../ui/index.js";

const api = crewFeature<FilesApi>("files");
export const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}`;

/** The chat area's box, so the page covers it and leaves the sidebar in place. */
function useChatArea(): CSSProperties {
  const [box, setBox] = useState<CSSProperties>({ inset: 0 });
  useLayoutEffect(() => {
    const main = document.querySelector("main");
    if (!main) return;
    const measure = () => { const rect = main.getBoundingClientRect(); setBox({ top: rect.top, left: rect.left, width: rect.width, height: rect.height }); };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(main);
    window.addEventListener("resize", measure);
    return () => { observer.disconnect(); window.removeEventListener("resize", measure); };
  }, []);
  return box;
}

type Loaded = { kind: "team"; listing: FilesListing } | { kind: "groups"; groups: ListGroup[] } | { kind: "activity"; entries: FilesActivity[] };

/** The Files page: folders on the left, the folder's files, and the open file's preview. */
export function FilesPage({ view }: { view: CrewView }) {
  const t = useT();
  const { place } = useFilesPage();
  const style = useChatArea();
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const back = useRef<HTMLButtonElement>(null);
  const request = useRef(0);
  const { roster } = view;

  const load = useCallback(async () => {
    const current = ++request.current;
    try {
      let next: Loaded;
      if (place.root === "activity") next = { kind: "activity", entries: await api.activity(null) };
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
  }, [place.root]);
  useEffect(() => { setLoaded(null); void load(); }, [load]);
  useCrewFeatureEvent("files", "changed", () => void load());
  useEffect(() => { back.current?.focus(); }, []);
  useEffect(() => {
    const escape = (event: KeyboardEvent) => { if (event.key === "Escape" && !event.defaultPrevented && !document.querySelector("dialog[open]")) filesPage.close(); };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);

  const go = (next: FilesPlace) => filesPage.go(next);
  const select = (root: FilesRootKey, path: string) => go({ root, folder: place.folder, path });
  const openPath = place.root === "activity" ? null : place.path;
  const openRoot = place.root === "activity" ? null : place.root;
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
  const heading = place.root === "activity" ? t("knowledge.files.activity") : place.root === "team" ? t("knowledge.files.team")
    : roster.bots.find((bot) => `bot:${bot.id}` === place.root)?.name ?? roster.channels.find((channel) => `channel:${channel.id}` === place.root)?.name ?? t("knowledge.files.files");

  return <div className="files-page" role="region" aria-label={t("knowledge.files.page")} style={style}>
    <header className="files-page-head">
      <Button ref={back} size="sm" icon={<ArrowLeft size={14} />} onClick={() => filesPage.close()}>{t("knowledge.backToChat")}</Button>
      <h2>{t("knowledge.files.files")}</h2>
    </header>
    <div className="files-page-body" data-preview={openPath ? "" : undefined}>
      <nav className="files-nav" aria-label={t("knowledge.files.folders")}>
        {navItem("team", t("knowledge.files.team"))}
        {navItem("activity", t("knowledge.files.activity"))}
        {roster.bots.length > 0 && <h3>{t("knowledge.files.bots")}</h3>}
        {roster.bots.map((bot) => navItem(`bot:${bot.id}`, bot.name, <BotAvatar bot={bot} size={20} />))}
        {roster.channels.length > 0 && <h3>{t("knowledge.files.channels")}</h3>}
        {roster.channels.map((channel) => navItem(`channel:${channel.id}`, channel.name, <ChannelAvatar size={20} />))}
      </nav>
      <section className="files-list" aria-label={heading}>
        {place.root !== "team" && <div className="files-toolbar">
          <h3 className="files-list-title">{heading}</h3>
          {place.root !== "activity" && <IconButton label={t("knowledge.files.showFolder")} title={t("knowledge.files.reveal")} icon={<FolderOpen size={16} />}
            onClick={() => void api.reveal(place.root as FilesRootKey, null).catch((error: Error) => view.report(error.message))} />}
        </div>}
        {problem ? <p role="alert" className="files-empty">{problem}</p>
          : !loaded ? <p className="files-empty">{t("knowledge.loading")}</p>
          : loaded.kind === "team" ? <TeamList files={loaded.listing.files} folders={loaded.listing.folders} folder={place.folder} selected={openRoot === "team" ? openPath : null}
            goFolder={(folder) => go({ root: "team", folder, path: null })} open={(path) => select("team", path)} report={view.report} changed={() => void load()}
            scope={<FilesScope scope={scope} />} emptyText={scope.emptyText} />
          : loaded.kind === "groups" ? <div className="files-list-body"><GroupedList groups={loaded.groups} selected={{ root: openRoot ?? "team", path: openPath }}
            open={select} empty={t(place.root.startsWith("bot:") ? "knowledge.files.botEmpty" : "knowledge.files.channelEmpty")} /></div>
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
        close={() => go({ ...place, path: null } as FilesPlace)} report={view.report} />}
    </div>
  </div>;
}
