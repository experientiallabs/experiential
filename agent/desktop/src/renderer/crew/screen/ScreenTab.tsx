import { useEffect, useState } from "react";
import type { ActivityEntry, ComputerExtension, ComputerPlace } from "../../../main/crew/computer/api.js";
import type { CrewBot } from "../../../shared.js";
import { useModelName } from "../../components/ModelPicker.js";
import { Button, Select, StatusDot, Switch } from "../../ui/index.js";
import { extensionOf, useCrewFeatureEvent, useCrewView } from "../view.js";
import { useCrewShell } from "../shell.js";
import { PermissionRows } from "./PermissionRows.js";
import { LocalApps } from "./LocalApps.js";
import { ShowAndTell } from "./ShowAndTell.js";
import { SandboxPanel } from "./SandboxPanel.js";
import { placeWord, usePin } from "./PlaceChip.js";
import { t, useT } from "../locales/use-locale.js";
import { SavedStepsList } from "./SavedSteps.js";
import { ScreenRoutines } from "./Routines.js";
import { ScreenView } from "./ScreenView.js";
import { clock, COMPUTER, computerApi, useComputer, useFrames } from "./state.js";

/** Bots whose access card was put away with Not now, for this session. */
const accessLater = new Set<string>();

export const placeOf = (bot: CrewBot | undefined): ComputerPlace => extensionOf<ComputerExtension>(bot, COMPUTER)?.place ?? "off";

const places = (): { id: ComputerPlace; title: string; line: string }[] => [
  { id: "off", title: t("browser.screen.pin.off"), line: t("browser.screen.tab.offLine") },
  { id: "auto", title: t("browser.screen.tab.auto"), line: t("browser.screen.tab.autoLine") },
  { id: "mac", title: t("browser.screen.pin.mac"), line: t("browser.screen.tab.macLine") },
  { id: "sandbox", title: t("browser.screen.pin.sandbox"), line: t("browser.screen.tab.sandboxLine") },
];
/** An action's outcome; a plain done says nothing. */
const outcomeWord = (outcome: ActivityEntry["outcome"]): string => outcome === "done" ? "" : t(`browser.screen.outcome.${outcome}`);

/** A bot's Screen tab: where it works, the screen and its controls, and its recent computer actions. */
export function ScreenTab({ bot, report }: { bot: CrewBot; report: (problem: string) => void }) {
  const t = useT();
  const { overview, reload, problem } = useComputer();
  const view = useCrewView();
  const shell = useCrewShell();
  const modelName = useModelName();
  const model = view.state.models.find((entry) => entry.id === bot.model);
  const [current, setCurrent] = useState(overview);
  useEffect(() => setCurrent(overview), [overview]);
  const frames = useFrames(bot.conversationId);
  const pin = usePin(bot.conversationId);
  const [allowBlind, setAllowBlind] = useState(false);
  useEffect(() => { void computerApi.visionOverride(bot.conversationId).then(setAllowBlind, () => {}); }, [bot.conversationId]);
  const [activity, setActivity] = useState<ActivityEntry[]>([]);
  const loadActivity = () => void computerApi.activity().then((list) => setActivity(list.filter((entry) => entry.botId === bot.id).slice(0, 6)), () => {});
  useEffect(loadActivity, [bot.id]);
  useCrewFeatureEvent(COMPUTER, "control", loadActivity);
  const [later, setLater] = useState(accessLater.has(bot.id));
  const saved = placeOf(bot);
  // Shown at once; the roster catches up a moment later.
  const [chosen, setChosen] = useState<ComputerPlace | null>(null);
  useEffect(() => setChosen(null), [saved]);
  const place = chosen ?? saved;
  async function choose(next: ComputerPlace) {
    setChosen(next);
    try { await computerApi.setPlace(bot.id, next); } catch (error) { setChosen(null); report((error as Error).message); }
  }
  if (!current) return <p className="text-xs text-muted">{problem || t("browser.loading")}</p>;
  const macReady = current.permissions.supported && current.permissions.screen === "granted" && current.permissions.accessibility;
  // One short state line under the choice, from what this computer reports; warnings carry a dot. "Off in Settings" is a notice row with one Turn on button.
  const onMac = place === "mac" || place === "auto";
  const turnOn = () => void computerApi.setSettings({ enabled: true }).then(setCurrent, (error: Error) => report(error.message));
  const status = !onMac ? null
    : !current.permissions.supported ? <><StatusDot status="waiting">{place === "mac" ? t("browser.screen.tab.notAvailable") : t("browser.screen.tab.sandboxOnly")}</StatusDot>
      {place === "mac" && <Button size="sm" onClick={() => void choose("sandbox")}>{t("computer.fix.useSandbox")}</Button>}</>
    : !current.settings.enabled ? <><span className="screen-works-notice">{t("browser.screen.tab.offInSettings")}</span><Button size="sm" onClick={turnOn}>{t("browser.screen.tab.turnOn")}</Button></>
    : !macReady ? <><StatusDot status="waiting">{t("browser.screen.tab.needsPermission")}</StatusDot>
      {later && <button type="button" className="screen-link" onClick={() => { accessLater.delete(bot.id); setLater(false); }}>{t("computer.permission.setUp")}</button>}</>
    : place === "mac" ? <StatusDot status="on">{t("browser.screen.tab.ready")}</StatusDot> : null;
  const shellOn = extensionOf<ComputerExtension>(bot, COMPUTER)?.shell !== false;
  const where = t("browser.screen.tab.where", { name: bot.name });
  return <div className="screen-tab">
    <section aria-label={where} className="screen-works">
      <div className="screen-works-row">
        <span className="screen-works-label" aria-hidden="true">{t("computer.tab.worksOn")}</span>
        <Select label={where} value={place} onChange={(next) => void choose(next)} options={places().map((entry) => ({ value: entry.id, label: entry.title, hint: entry.line }))} />
      </div>
      {status && <p className="screen-works-status">{status}</p>}
      {pin?.by === "user" && <p className="screen-note" role="note">{t("browser.screen.tab.pinned", { place: placeWord(pin.place) })}</p>}
    </section>
    {place !== "off" && model?.vision === false && <div className="screen-callout" role="note">
      <span className="min-w-0 flex-1">{allowBlind ? t("browser.screen.tab.blindAllowed", { model: modelName(bot.model), name: bot.name }) : t("browser.screen.tab.blind", { model: modelName(bot.model), name: bot.name })}</span>
      <Button size="sm" onClick={() => shell.openSettings(bot.id, "model")}>{t("computer.fix.chooseModel")}</Button>
      <Button size="sm" onClick={() => void computerApi.setVisionOverride(bot.conversationId, !allowBlind).then(() => setAllowBlind(!allowBlind), (error: Error) => report(error.message))}>{allowBlind ? t("browser.screen.tab.withhold") : t("browser.screen.tab.allow")}</Button>
    </div>}
    {onMac && current.settings.enabled && !macReady && !later && <section aria-label={t("browser.screen.tab.access")}>
      <PermissionRows overview={current} changed={(next) => { setCurrent(next); void reload(); }} dismiss={() => { accessLater.add(bot.id); setLater(true); }} />
    </section>}
    {(place === "sandbox" || place === "auto") && <SandboxPanel botId={bot.id} botName={bot.name} />}
    {(place === "mac" || place === "auto" || frames.length > 0) && <ScreenView overview={current} conversationId={bot.conversationId} frames={frames} botName={bot.name} botId={bot.id}
      chat={{ kind: "bot", id: bot.id }} canPoint={current.settings.enabled} displayId={extensionOf<ComputerExtension>(bot, COMPUTER)?.display ?? null} report={report} />}
    {(place === "mac" || place === "auto") && <ShowAndTell overview={current} conversationId={bot.conversationId} report={report} />}
    <LocalApps botId={bot.id} report={report} />
    <section aria-label={t("browser.screen.tab.accessTitle")}>
      <h3>{t("browser.screen.tab.accessTitle")}</h3>
      <label className="screen-switch-row">
        <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{t("browser.screen.tab.shell")}</span><span className="block truncate text-[12px] text-muted">{t("browser.screen.tab.shellLine")}</span></span>
        <Switch checked={shellOn} label={t("browser.screen.tab.shellLabel", { name: bot.name })}
          onChange={(event) => void computerApi.setShell(bot.id, event.target.checked).catch((error: Error) => report(error.message))} />
      </label>
    </section>
    {(place === "mac" || place === "auto") && current.settings.savedSteps && <SavedStepsList botId={bot.id} report={report} />}
    {place !== "off" && <ScreenRoutines bot={bot} place={place} pin={pin} />}
    {activity.length > 0 && <section aria-label={t("browser.screen.tab.recent")}>
      <h3>{t("browser.screen.tab.recentTitle")}</h3>
      <ol className="screen-activity">{activity.map((entry) => <li key={entry.id}>
        <span className="min-w-0 flex-1 truncate">{entry.action}{entry.target ? <span className="text-muted"> · {entry.target}</span> : null}</span>
        {outcomeWord(entry.outcome) && <span className="text-muted" data-outcome={entry.outcome}>{outcomeWord(entry.outcome)}</span>}
        <time className="text-muted">{clock(entry.at)}</time>
      </li>)}</ol>
    </section>}
  </div>;
}
