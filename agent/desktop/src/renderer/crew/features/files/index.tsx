import { Folder } from "lucide-react";
import { useEffect } from "react";
import type { FilesApi } from "../../../../main/crew-features/files-types.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { paletteCommands } from "../../slots/palette.js";
import { workspaceEntries } from "../../slots/workspace.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { chatKey, FilesPage } from "./FilesPage.js";
import { Library } from "./Library.js";
import { EveryLibraryDialog } from "./EveryLibrary.js";
import { openEveryLibrary } from "./every-library-state.js";
import { WorkingFolder } from "./WorkingFolder.js";
import { filesPage, useFilesPage } from "./state.js";
import { addCommentChip } from "../knowledge-slots/chips.js";
import { t as translate, useT } from "../../locales/use-locale.js";

/**
 * Files: a sidebar entry opening the Files page (team files, each bot's and channel's folder,
 * activity), a Library tab on bots and a Files tab on channels.
 */

const api = crewFeature<FilesApi>("files");

/** The page while open, and a comment waiting for its chat's message box. */
function FilesOverlay({ view }: { view: CrewView }) {
  const { open, pending } = useFilesPage();
  useEffect(() => {
    if (!pending) return;
    const [kind, id] = pending.chatKey.split(":") as ["bot" | "channel", string];
    if (!view.selected || chatKey(view.selected) !== pending.chatKey) {
      filesPage.close();
      view.select({ kind, id });
      return;
    }
    filesPage.queue(null);
    addCommentChip({ chatKey: pending.chatKey, commentId: pending.commentId, label: pending.label, text: pending.text });
    void api.setComment(pending.commentId, "inserted").catch((error: Error) => view.report(error.message));
  }, [pending, view]);
  useEffect(() => { if (pending && open) filesPage.close(); }, [pending, open]);
  return open ? <FilesPage view={view} /> : null;
}

workspaceEntries.register({ id: "files", order: 30, label: () => translate("knowledge.files.files"), description: () => translate("ui.wsFiles"), icon: <Folder size={16} />, open: () => filesPage.open("team"),
  useOpen: () => useFilesPage().open });
paletteCommands.register({ id: "files-recent", order: 31, label: () => translate("knowledge.files.recent"), run: () => filesPage.open("activity") });
overlays.register({ id: "files", render: (view) => <FilesOverlay key="files" view={view} /> });
// Every bot's library (its pages, apps and files), from a bot's Library or the palette once there are two bots.
overlays.register({ id: "files-every-library", render: (view) => <EveryLibraryDialog key="files-every-library" view={view} /> });
paletteCommands.register({ id: "files-every-library", order: 32, label: () => translate("shell2.library.every"), hidden: (view) => view.roster.bots.length < 2, run: () => openEveryLibrary() });
// Slot labels are read at render, so a getter follows the window's language.
profileTabs.register({ id: "files", get label() { return translate("shell2.library.tab"); }, appliesTo: ["bot"], place: "panel", render: ({ bot, view }) => bot ? <Library key={bot.id} bot={bot} view={view} /> : null });
// A channel's files open on the Files page (`openWork`); nothing draws in the panel.
profileTabs.register({ id: "files-channel", order: 35, get label() { return translate("crew.profile.files"); }, appliesTo: ["channel"], place: "work",
  openWork: ({ channel }) => { if (channel) filesPage.open(`channel:${channel.id}`); }, render: () => null });
// A channel's folder on its Room settings page: where it works, Change and Show in folder.
profileTabs.register({ id: "folder", order: 30, get label() { return translate("crew.profile.folder"); }, appliesTo: ["channel"], place: "settings",
  keywords: () => ["project", "directory", "files"],
  summary: ({ channel }) => channel ? channel.folder.kind === "project" ? channel.folder.path.split(/[\\/]/).filter(Boolean).at(-1) : translate("shellui.settings.summary.private") : undefined,
  render: ({ channel, view }) => channel ? <ChannelFolder key={channel.id} chat={{ kind: "channel", id: channel.id }} view={view} /> : null });
function ChannelFolder({ chat, view }: { chat: { kind: "channel"; id: string }; view: CrewView }) {
  return <WorkingFolder chat={chat} view={view} working={view.activity(chat).working} />;
}
