import { profileTabs } from "../../slots/profile-tabs.js";
import { ApiTab } from "./ApiTab.js";
import { t } from "../../locales/use-locale.js";

profileTabs.register({ id: "botapi", order: 80, get label() { return t("sharing.botapi.tab"); }, appliesTo: ["bot"], place: "settings", render: ({ bot, view }) => bot ? <ApiTab bot={bot} view={view} /> : null });
