import { useState } from "react";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { ToolsTab } from "./ToolsTab.js";
import { t, useT } from "../../locales/use-locale.js";
import { SettingsRow, SettingsSection, Switch } from "../../../ui/index.js";

/** Show tool calls: a setting of this computer, read before the first chat renders. */
const SHOW_TOOL_CALLS = "crew.showToolCalls";

function readShowToolCalls(): boolean {
  try { return localStorage.getItem(SHOW_TOOL_CALLS) === "1"; } catch { return false; }
}
function applyShowToolCalls(on: boolean): void {
  document.documentElement.dataset.crewToolCalls = on ? "shown" : "hidden";
}
applyShowToolCalls(readShowToolCalls());

function ToolCallsSetting() {
  const t = useT();
  const [on, setOn] = useState(readShowToolCalls);
  const change = (value: boolean) => {
    setOn(value);
    applyShowToolCalls(value);
    try { localStorage.setItem(SHOW_TOOL_CALLS, value ? "1" : "0"); } catch { /* Kept for this window only. */ }
  };
  return <SettingsSection>
    <SettingsRow title={t("shellui.tools.showCalls")} description={t("shellui.tools.showCallsHint")} controlId="crew-tool-calls">
      <Switch id="crew-tool-calls" checked={on} onChange={(event) => change(event.target.checked)} />
    </SettingsRow>
  </SettingsSection>;
}

profileTabs.register({ id: "tools", order: 20, get label() { return t("shellui.tools.title"); }, appliesTo: ["bot"], place: "settings", render: ({ bot, view }) => bot ? <ToolsTab key={bot.id} bot={bot} view={view} /> : null });
settingsSections.register({ id: "tools", order: 40, get label() { return t("shellui.tools.callsSection"); }, render: () => <ToolCallsSetting /> });
