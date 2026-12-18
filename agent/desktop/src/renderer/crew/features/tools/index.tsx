import { useState } from "react";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { ToolsTab } from "./ToolsTab.js";
import { t, useT } from "../../locales/use-locale.js";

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
  return <section aria-label={t("shellui.tools.callsSection")}>
    <label className="flex cursor-pointer items-center justify-between gap-4">
      <span className="settings-row-title">{t("shellui.tools.showCalls")}</span>
      <input type="checkbox" role="switch" className="browser-access-switch" aria-describedby="crew-tool-calls-description" checked={on} onChange={(event) => change(event.target.checked)} />
    </label>
    <p id="crew-tool-calls-description" className="mt-1 text-xs text-muted">{t("shellui.tools.showCallsHint")}</p>
  </section>;
}

profileTabs.register({ id: "tools", order: 20, get label() { return t("shellui.tools.title"); }, appliesTo: ["bot"], render: ({ bot, view }) => bot ? <ToolsTab key={bot.id} bot={bot} view={view} /> : null });
settingsSections.register({ id: "tools", order: 40, get label() { return t("shellui.tools.callsSection"); }, render: () => <ToolCallsSetting /> });
