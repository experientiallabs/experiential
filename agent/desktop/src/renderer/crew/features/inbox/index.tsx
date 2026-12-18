// Crew's inbox renderer module: notifications in the Inbox panel, unread pulses and dividers, the guided tour and Help.
import { t } from "../../locales/use-locale.js";
import { inboxSections } from "../../slots/inbox.js";
import { eventRenderer, messageRenderers } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { settingsSections } from "../../slots/settings.js";
import { shell } from "../shell/api.js";
import { HelpSettings } from "./help.js";
import { Notices, useUnreadNotices } from "./notices.js";
import { TourHost } from "./tour.js";
import { NewDivider, UnreadPulse, UnseenBridge } from "./unseen.js";

inboxSections.register({
  id: "notifications", order: 10, render: (props) => <Notices {...props} />,
  useUnread: useUnreadNotices, markAllRead: () => void shell.markAllRead().catch(() => {}),
});
overlays.register({ id: "inbox-unseen", order: 21, render: (view) => <><UnseenBridge view={view} /><UnreadPulse /></> });
overlays.register({ id: "inbox-tour", order: 22, render: (view) => <TourHost view={view} /> });
messageRenderers.register(eventRenderer({ id: "inbox-new-divider", event: "run_start", render: ({ turn, view }) => <NewDivider turn={turn} view={view} /> }));
settingsSections.register({ id: "help", order: 88, get label() { return t("tour.help"); }, render: () => <HelpSettings /> });
