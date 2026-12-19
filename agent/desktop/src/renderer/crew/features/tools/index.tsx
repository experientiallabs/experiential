import { profileTabs } from "../../slots/profile-tabs.js";
import { ToolsTab } from "./ToolsTab.js";
import { t } from "../../locales/use-locale.js";

// Whether a reply shows its tool steps is one switch, "Show tool steps" on the Chat settings page.
profileTabs.register({ id: "tools", order: 20, get label() { return t("shellui.tools.title"); }, appliesTo: ["bot"], place: "settings", render: ({ bot, view }) => bot ? <ToolsTab key={bot.id} bot={bot} view={view} /> : null });
