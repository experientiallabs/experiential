import { useEffect, useState } from "react";
import type { ActivityEntry, ComputerOverview, HelperState } from "../../../main/crew/computer/api.js";
import { SettingsGroup, SettingsRow } from "../../components/SettingsSections.js";
import { EmptyState, IconButton, Kbd, Switch } from "../../ui/index.js";
import { ExternalLink } from "lucide-react";
import { readAdvanced } from "../../components/SettingsDialog.js";
import { t, useT } from "../locales/use-locale.js";
import { useCrewView } from "../view.js";
import { PermissionRows } from "./PermissionRows.js";
import { SavedStepsList } from "./SavedSteps.js";
import { clock, computerApi, useComputer, useFrameUrl } from "./state.js";
import { technicalNow } from "../discovery/gates.js";

/** Electron's accelerator in macOS key symbols: CommandOrControl+Shift+Escape → ⌘⇧Esc. */
/** "Press ⌘⇧Esc from any app.", the shortcut one keycap group, the sentence whole from the pack. */
function ShortcutLine({ accelerator }: { accelerator: string }) {
  const t = useT();
  const [before, after = ""] = t("browser.screen.settings.stopShortcut").split("{shortcut}");
  return <>{before}<span className="screen-keys"><Kbd keys={shortcutParts(accelerator)} /></span>{after}</>;
}

export function shortcutLabel(accelerator: string): string { return shortcutParts(accelerator).join(""); }
/** Each key of an accelerator in macOS key symbols, one per keycap. */
function shortcutParts(accelerator: string): string[] {
  const symbols: Record<string, string> = { CommandOrControl: "⌘", Command: "⌘", Control: "⌃", Shift: "⇧", Alt: "⌥", Option: "⌥", Escape: "Esc" };
  return accelerator.split("+").map((part) => symbols[part] ?? part);
}
const helperWord = (status: HelperState["status"]): string => t(`browser.screen.helper.${status}`);
const outcomeWord = (outcome: ActivityEntry["outcome"]): string => t(`browser.screen.outcome.${outcome}`);

/** Settings → Computer use: the app-wide switch, permissions, the stop shortcut and the activity log. */
export function ComputerSettings() {
  const t = useT();
  const { overview, problem } = useComputer();
  const view = useCrewView();
  const [current, setCurrent] = useState<ComputerOverview | null>(null);
  const [activity, setActivity] = useState<ActivityEntry[]>([]);
  const [error, setError] = useState("");
  const [advanced] = useState(readAdvanced);
  const [helper, setHelper] = useState<HelperState | null>(null);
  useEffect(() => { void computerApi.helper().then(setHelper, () => {}); }, [overview?.settings]);
  useEffect(() => setCurrent(overview), [overview]);
  useEffect(() => { void computerApi.activity().then(setActivity, () => {}); }, [overview?.control]);
  if (!current) return <p className="text-xs text-muted">{problem || t("browser.loading")}</p>;
  async function change(key: "enabled" | "keepAwake" | "pointAnywhere" | "showAndTell" | "savedSteps", value: boolean) {
    setError("");
    try { setCurrent(await computerApi.setSettings({ [key]: value })); } catch (failure) { setError((failure as Error).message); }
  }
  return <>
    <SettingsGroup title={t("browser.screen.settings.thisMac")}>
      <SettingsRow title={t("browser.screen.settings.computerUse")} description={t("browser.screen.settings.computerUseLine")}>
        <Switch label={t("browser.screen.settings.computerUse")} checked={current.settings.enabled} onChange={(event) => void change("enabled", event.target.checked)} />
      </SettingsRow>
      <SettingsRow title={t("browser.screen.settings.keepAwake")} description={t("browser.screen.settings.keepAwakeLine")}>
        <Switch label={t("browser.screen.settings.keepAwake")} checked={current.settings.keepAwake} onChange={(event) => void change("keepAwake", event.target.checked)} />
      </SettingsRow>
      <SettingsRow title={t("browser.screen.settings.pointAnywhere")} description={t("browser.screen.settings.pointAnywhereLine")}>
        <Switch label={t("browser.screen.settings.pointAnywhere")} disabled={!current.settings.enabled} checked={current.settings.pointAnywhere} onChange={(event) => void change("pointAnywhere", event.target.checked)} />
      </SettingsRow>
      <SettingsRow title={t("browser.screen.settings.showTell")} description={t("browser.screen.settings.showTellLine")}>
        <Switch label={t("browser.screen.settings.showTell")} disabled={!current.settings.enabled} checked={current.settings.showAndTell} onChange={(event) => void change("showAndTell", event.target.checked)} />
      </SettingsRow>
      <SettingsRow title={t("browser.screen.settings.stopAll")} description={current.shortcut.registered ? <ShortcutLine accelerator={current.shortcut.accelerator} /> : current.settings.enabled ? t("browser.screen.settings.stopHeld") : undefined}>
        <button type="button" className="button" onClick={() => void computerApi.stopAll()}>{t("browser.screen.settings.stopNow")}</button>
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("browser.screen.settings.permissions")}>
      <div className="py-3"><PermissionRows overview={current} changed={setCurrent} /></div>
      {/* The helper process is a diagnostic; Advanced mode shows it. */}
      {technicalNow() && helper && helper.status !== "unavailable" && <SettingsRow title={t("browser.screen.settings.helper")} description={helper.problem ?? (helper.restarts ? t("browser.screen.settings.restarted", { count: helper.restarts }) : undefined)}>
        <span className="settings-value">{helperWord(helper.status)}</span>
      </SettingsRow>}
    </SettingsGroup>
    <SettingsGroup title={t("browser.screen.settings.whoWhere")}>
      <Computers />
    </SettingsGroup>
    <SettingsGroup title={t("browser.screen.settings.savedSteps")}>
      <SettingsRow title={t("screen.steps.setting")} description={current.platform === "darwin" ? undefined : t("screen.steps.settingMacOnly")}>
        <Switch label={t("screen.steps.setting")} checked={current.settings.savedSteps} onChange={(event) => void change("savedSteps", event.target.checked)} />
      </SettingsRow>
      <SavedStepsList manage names={new Map(view.roster.bots.map((bot) => [bot.id, bot.name]))} report={(problem) => setError(problem)} />
    </SettingsGroup>
    <SettingsGroup title={t("browser.screen.settings.activity")}>
      {activity.length ? <ol className="screen-activity py-2">{activity.slice(0, 30).map((entry) => <li key={entry.id}>
        <span className="min-w-0 flex-1 truncate"><strong className="font-medium">{entry.botName}</strong> {entry.action}{entry.target ? <span className="text-muted"> · {entry.target}</span> : null}</span>
        <span className="text-muted">{outcomeWord(entry.outcome)}</span>
        <time className="text-muted">{clock(entry.at)}</time>
      </li>)}</ol> : <EmptyState>{t("browser.screen.settings.activityEmpty")}</EmptyState>}
      {activity.length > 0 && <div className="flex justify-end pb-3"><button type="button" className="button" onClick={() => void computerApi.clearActivity().then(() => setActivity([]))}>{t("browser.screen.settings.clear")}</button></div>}
      {/* The raw settings file is technical detail: a row of its own in Advanced mode, never a lone link (S15). */}
      {advanced && <SettingsRow title={t("browser.screen.settings.openFile")}>
        <IconButton label={t("browser.screen.settings.openFile")} icon={<ExternalLink size={14} />} onClick={() => void computerApi.openSettingsFile().catch((failure: Error) => setError(failure.message))} />
      </SettingsRow>}
    </SettingsGroup>
    {error && <p role="alert" className="text-xs text-danger">{error}</p>}
  </>;
}

/** Every bot that may use a computer: where it works, whether it is using it now, and its latest picture. */
function Computers() {
  const t = useT();
  const [list, setList] = useState<Awaited<ReturnType<typeof computerApi.computers>> | null>(null);
  const { overview } = useComputer();
  useEffect(() => { void computerApi.computers().then(setList, () => setList([])); }, [overview?.control]);
  if (!list?.length) return <p className="py-3 text-xs text-muted">{t("browser.screen.settings.noComputers")}</p>;
  return <ul className="screen-computers">{list.map((entry) => <li className="screen-computer" key={entry.botId}>
    {entry.frame && <Thumb conversationId={entry.frame.conversationId} id={entry.frame.id} />}
    <span className="min-w-0 flex-1"><strong className="block truncate font-medium">{entry.name}</strong><span className="block text-meta text-muted">{t(`browser.screen.settings.place.${entry.place}`)}</span></span>
    <span className="text-meta text-muted">{entry.working ? t("browser.screen.settings.working") : t("browser.screen.settings.idle")}</span>
  </li>)}</ul>;
}
function Thumb({ conversationId, id }: { conversationId: string; id: string }) {
  const url = useFrameUrl(conversationId, id);
  return url ? <img className="screen-computer-thumb" src={url} alt="" /> : null;
}
