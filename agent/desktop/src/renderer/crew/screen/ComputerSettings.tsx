import { useEffect, useState } from "react";
import type { ActivityEntry, ComputerOverview, HelperState } from "../../../main/crew/computer/api.js";
import { SettingsGroup, SettingsRow } from "../../components/SettingsSections.js";
import { useCrewView } from "../view.js";
import { PermissionRows } from "./PermissionRows.js";
import { SavedStepsList } from "./SavedSteps.js";
import { clock, computerApi, useComputer } from "./state.js";

/** Electron's accelerator in macOS key symbols: CommandOrControl+Shift+Escape → ⌘⇧Esc. */
export function shortcutLabel(accelerator: string): string {
  const symbols: Record<string, string> = { CommandOrControl: "⌘", Command: "⌘", Control: "⌃", Shift: "⇧", Alt: "⌥", Option: "⌥", Escape: "Esc" };
  return accelerator.split("+").map((part) => symbols[part] ?? part).join("");
}
const helperWords: Record<HelperState["status"], string> = { starting: "Starting", running: "Running", restarting: "Restarting", stopped: "Stopped", unavailable: "Not in this build" };
const outcomeWords: Record<ActivityEntry["outcome"], string> = { done: "Done", failed: "Failed", stopped: "Stopped", paused: "Paused for you" };

/** Settings → Computer use: the app-wide switch, permissions, the stop shortcut and the activity log. */
export function ComputerSettings() {
  const { overview, problem } = useComputer();
  const view = useCrewView();
  const [current, setCurrent] = useState<ComputerOverview | null>(null);
  const [activity, setActivity] = useState<ActivityEntry[]>([]);
  const [error, setError] = useState("");
  const [helper, setHelper] = useState<HelperState | null>(null);
  useEffect(() => { void computerApi.helper().then(setHelper, () => {}); }, [overview?.settings]);
  useEffect(() => setCurrent(overview), [overview]);
  useEffect(() => { void computerApi.activity().then(setActivity, () => {}); }, [overview?.control]);
  if (!current) return <p className="text-xs text-muted">{problem || "Loading..."}</p>;
  async function change(key: "enabled" | "keepAwake" | "pointAnywhere" | "showAndTell", value: boolean) {
    setError("");
    try { setCurrent(await computerApi.setSettings({ [key]: value })); } catch (failure) { setError((failure as Error).message); }
  }
  return <>
    <SettingsGroup title="This Mac">
      <SettingsRow title="Computer use" description="Bots you allow in their Screen tab can see and use this Mac. Each kind of action asks first.">
        <input type="checkbox" role="switch" className="browser-access-switch" aria-label="Computer use" checked={current.settings.enabled} onChange={(event) => void change("enabled", event.target.checked)} />
      </SettingsRow>
      <SettingsRow title="Keep the display awake" description="While a bot is using the screen.">
        <input type="checkbox" role="switch" className="browser-access-switch" aria-label="Keep the display awake" checked={current.settings.keepAwake} onChange={(event) => void change("keepAwake", event.target.checked)} />
      </SettingsRow>
      <SettingsRow title="Point and ask from any app" description="Hold ⌃⌥ over something, or move while holding, then ask the open bot about it.">
        <input type="checkbox" role="switch" className="browser-access-switch" aria-label="Point and ask from any app" disabled={!current.settings.enabled} checked={current.settings.pointAnywhere} onChange={(event) => void change("pointAnywhere", event.target.checked)} />
      </SettingsRow>
      <SettingsRow title="Show and tell" description="Triple-tap ⌃ to record what you do for the open bot; again to stop.">
        <input type="checkbox" role="switch" className="browser-access-switch" aria-label="Show and tell" disabled={!current.settings.enabled} checked={current.settings.showAndTell} onChange={(event) => void change("showAndTell", event.target.checked)} />
      </SettingsRow>
      <SettingsRow title="Stop all computer use" description={current.shortcut.registered ? `Press ${shortcutLabel(current.shortcut.accelerator)} from any app.` : current.settings.enabled ? "Another app holds the shortcut; use this button." : undefined}>
        <button type="button" className="button" onClick={() => void computerApi.stopAll()}>Stop now</button>
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title="Permissions">
      <div className="py-3"><PermissionRows overview={current} changed={setCurrent} /></div>
      {helper && helper.status !== "unavailable" && <SettingsRow title="Native helper" description={helper.problem ?? (helper.restarts ? `Restarted ${helper.restarts} times.` : undefined)}>
        <span className="settings-value">{helperWords[helper.status]}</span>
      </SettingsRow>}
    </SettingsGroup>
    <SettingsGroup title="Saved steps">
      <SavedStepsList manage names={new Map(view.roster.bots.map((bot) => [bot.id, bot.name]))} report={(problem) => setError(problem)} />
    </SettingsGroup>
    <SettingsGroup title="Activity">
      {activity.length ? <ol className="screen-activity py-2">{activity.slice(0, 30).map((entry) => <li key={entry.id}>
        <span className="min-w-0 flex-1 truncate"><strong className="font-medium">{entry.botName}</strong> {entry.action}{entry.target ? <span className="text-muted"> · {entry.target}</span> : null}</span>
        <span className="text-muted">{outcomeWords[entry.outcome]}</span>
        <time className="text-muted">{clock(entry.at)}</time>
      </li>)}</ol> : <p className="py-3 text-xs text-muted">Every computer action a bot takes is listed here.</p>}
      {activity.length > 0 && <div className="flex justify-end pb-3"><button type="button" className="button" onClick={() => void computerApi.clearActivity().then(() => setActivity([]))}>Clear</button></div>}
    </SettingsGroup>
    {error && <p role="alert" className="text-xs text-danger">{error}</p>}
  </>;
}
