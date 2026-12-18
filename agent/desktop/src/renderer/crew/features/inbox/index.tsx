// Crew's inbox renderer module: the notifications drawer, unread pulses and dividers, the guided tour and Help.
import { t } from "../../locales/use-locale.js";
import { headerActions } from "../../slots/header.js";
import { eventRenderer, messageRenderers } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { settingsSections } from "../../slots/settings.js";
import { BellButton, DrawerShortcut, NotificationsDrawer } from "./drawer.js";
import { HelpSettings, ShortcutsDialog } from "./help.js";
import { TourHost } from "./tour.js";
import { NewDivider, UnreadPulse, UnseenBridge } from "./unseen.js";

headerActions.register({ id: "inbox-bell", order: 90, render: () => <BellButton /> });
overlays.register({ id: "inbox-drawer", order: 20, render: (view) => <><DrawerShortcut /><NotificationsDrawer view={view} /></> });
overlays.register({ id: "inbox-unseen", order: 21, render: (view) => <><UnseenBridge view={view} /><UnreadPulse /></> });
overlays.register({ id: "inbox-tour", order: 22, render: (view) => <TourHost view={view} /> });
overlays.register({ id: "inbox-shortcuts", order: 23, render: () => <ShortcutsDialog /> });
messageRenderers.register(eventRenderer({ id: "inbox-new-divider", event: "run_start", render: ({ turn, view }) => <NewDivider turn={turn} view={view} /> }));
settingsSections.register({ id: "help", order: 88, get label() { return t("tour.help"); }, render: () => <HelpSettings /> });
