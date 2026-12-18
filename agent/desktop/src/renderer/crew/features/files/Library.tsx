import { useCallback, useEffect, useState } from "react";
import type { CrewBot, CrewChannel } from "../../../../shared.js";
import type { FilesApi, FilesBotExtension, FilesEntry, FilesLibraryGroup, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, extensionOf, useCrewFeatureEvent } from "../../view.js";
import { useT } from "../../locales/use-locale.js";
import { baseName, notSharedHint, rowMeta } from "./format.js";
import { WorkingFolder } from "./WorkingFolder.js";
import { ChangedHere } from "./ChangedHere.js";
import { filesPage } from "./state.js";
import { openFileBeside } from "../knowledge-slots/panes.js";

const api = crewFeature<FilesApi>("files");
const SHOWN = 20;

function Group({ group, single, open }: { group: FilesLibraryGroup; single: boolean; open(path: string): void }) {
  const t = useT();
  const [all, setAll] = useState(false);
  return <section className="files-lib-group" aria-label={group.label}>
    {!single && <h4>{group.label}</h4>}
    {(all ? group.files : group.files.slice(0, SHOWN)).map((file: FilesEntry) => <button key={file.path} type="button" className="files-lib-row" title={file.path}
      onClick={() => open(file.path)}>
      <span className="truncate">{baseName(file.path)}</span>
      <span className="files-meta truncate" title={file.shared === false ? notSharedHint() : undefined}>{rowMeta(file)}</span>
    </button>)}
    {!all && group.files.length > SHOWN && <button type="button" className="files-more" onClick={() => setAll(true)}>{t("knowledge.showAll", { count: group.files.length })}</button>}
  </section>;
}

/** A bot's Library (its folder, and what it changed in channels and team files) or a channel's files, in the profile panel. */
export function Library({ bot, channel, view }: { bot?: CrewBot; channel?: CrewChannel; view: CrewView }) {
  const t = useT();
  const [groups, setGroups] = useState<FilesLibraryGroup[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const root: FilesRootKey | null = bot ? `bot:${bot.id}` : channel ? `channel:${channel.id}` : null;
  const load = useCallback(() => {
    if (!root) return;
    const read = bot ? api.library(bot.id) : api.list(root).then((listing) => [{ root, label: listing.label, files: listing.files }]);
    void read.then((next) => { setGroups(next); setProblem(null); }, (error: Error) => setProblem(error.message));
  }, [root, bot?.id]);
  useEffect(load, [load]);
  useCrewFeatureEvent("files", "changed", load);
  // A finished reply may have written files.
  const working = root ? view.activity(bot ? { kind: "bot", id: bot.id } : { kind: "channel", id: channel!.id }).working : false;
  useEffect(() => { if (!working) load(); }, [working, load]);

  const canEdit = extensionOf<FilesBotExtension>(bot, "files")?.canEditTeamFiles === true;
  const shown = groups?.filter((group) => group.files.length) ?? [];
  return <div className="files-library">
    {root && <WorkingFolder chat={bot ? { kind: "bot", id: bot.id } : { kind: "channel", id: channel!.id }} view={view} working={working} />}
    {bot && <label className="files-switch">
      <span><strong>{t("knowledge.files.canEdit")}</strong><span className="files-meta">{t(canEdit ? "knowledge.files.canEditOn" : "knowledge.files.canEditOff")}</span></span>
      <input type="checkbox" role="switch" className="browser-access-switch" checked={canEdit} onChange={(event) => void api.setCanEditTeam(bot.id, event.target.checked)
        .then(() => view.refresh()).catch((error: Error) => view.report(error.message))} />
    </label>}
    {bot && <ChangedHere bot={bot} view={view} />}
    <div className="files-lib-head">
      <h3>{t("crew.profile.files")}</h3>
      {root && <button type="button" className="files-link" onClick={() => filesPage.open(root)}>{t("knowledge.files.openInFiles")}</button>}
    </div>
    {problem ? <p role="alert" className="files-meta">{problem}</p>
      : !groups ? <p className="files-meta">{t("knowledge.loading")}</p>
      : !shown.length ? <p className="files-meta">{bot ? t("knowledge.files.libraryEmpty", { bot: bot.name }) : t("knowledge.files.channelEmpty")}</p>
      : shown.map((group) => <Group key={group.root} group={group} single={shown.length === 1 && group.root === root}
        open={(path) => {
          // Beside the chat when one is open (the file stays next to the conversation); otherwise the Files page.
          if (view.conversationId) openFileBeside(view.conversationId, { root: group.root, path });
          else filesPage.open(group.root, path, group.root === "team" && path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "");
        }} />)}
  </div>;
}
