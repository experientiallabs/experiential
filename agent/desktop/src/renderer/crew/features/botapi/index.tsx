import { profileTabs } from "../../slots/profile-tabs.js";
import { ApiTab } from "./ApiTab.js";

profileTabs.register({ id: "botapi", order: 80, label: "API", appliesTo: ["bot"], render: ({ bot, view }) => bot ? <ApiTab bot={bot} view={view} /> : null });
