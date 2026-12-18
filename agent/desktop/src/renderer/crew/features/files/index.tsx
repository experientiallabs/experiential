import { useEffect } from "react";
import type { FilesApi } from "../../../../main/crew-features/files-types.js";
import { Section } from "../../CrewSidebar.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { sidebarSections } from "../../slots/sidebar.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { chatKey, FilesPage } from "./FilesPage.js";
import { Library } from "./Library.js";
import { filesPage, useFilesPage } from "./state.js";
import { addCommentChip } from "../knowledge-slots/chips.js";
import { t as translate, useT } from "../../locales/use-locale.js";

/**
 * Files: a sidebar entry opening the Files page (team files, each bot's and channel's folder,
 * activity), a Library tab on bots and a Files tab on channels.
 */

const api = crewFeature<FilesApi>("files");

function FilesNav() {
  const t = useT();
  const { open, place } = useFilesPage();
  return <Section title={t("knowledge.files.files")}>
    <button type="button" className="crew-row" aria-label={t("knowledge.files.team")} aria-current={open && place.root === "team" ? "page" : undefined} onClick={() => filesPage.open("team")}>
      <span className="crew-row-copy"><strong>{t("knowledge.files.team")}</strong><span>{t("knowledge.files.sharedWithEvery")}</span></span></button>
    <button type="button" className="crew-row" aria-label={t("knowledge.files.recent")} aria-current={open && place.root === "activity" ? "page" : undefined} onClick={() => filesPage.open("activity")}>
      <span className="crew-row-copy"><strong>{t("knowledge.files.recent")}</strong><span>{t("knowledge.files.recentHint")}</span></span></button>
  </Section>;
}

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

sidebarSections.register({ id: "files", order: 70, render: () => <FilesNav key="files" /> });
overlays.register({ id: "files", render: (view) => <FilesOverlay key="files" view={view} /> });
// Slot labels are read at render, so a getter follows the window's language.
profileTabs.register({ id: "files", get label() { return translate("knowledge.files.libraryTab"); }, appliesTo: ["bot"], inLibrary: true, render: ({ bot, view }) => <Library key={bot?.id} bot={bot} view={view} /> });
profileTabs.register({ id: "files-channel", get label() { return translate("crew.profile.files"); }, appliesTo: ["channel"], render: ({ channel, view }) => <Library key={channel?.id} channel={channel} view={view} /> });
