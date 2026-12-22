// Crew's updates renderer module: registers its slot entries.
import { t } from "../../locales/use-locale.js";
import { windowNotices } from "../../slots/notices.js";
import { overlays } from "../../slots/overlays.js";
import { settingsSections } from "../../slots/settings.js";
import { sidebarSections } from "../../slots/sidebar.js";
import { InstallFailedBanner, ReleaseNotesOverlay, UpdateRow, WhatsNewDialog } from "./chrome.js";
import { UpdatesSettings } from "./settings.js";

settingsSections.register({ id: "updates", order: 85, get label() { return t("updates.section"); }, render: () => <UpdatesSettings /> });
sidebarSections.register({ id: "updates", order: 200, render: (view) => <UpdateRow view={view} /> });
windowNotices.register({ id: "updates-failed", order: 60, render: () => <InstallFailedBanner /> });
overlays.register({ id: "updates-whats-new", order: 61, render: () => <WhatsNewDialog /> });
overlays.register({ id: "updates-release-notes", order: 62, render: () => <ReleaseNotesOverlay /> });
