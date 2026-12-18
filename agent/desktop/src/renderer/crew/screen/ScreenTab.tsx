import { useEffect, useState } from "react";
import type { ActivityEntry, ComputerExtension, ComputerPlace } from "../../../main/crew/computer/api.js";
import type { CrewBot } from "../../../shared.js";
import { useModelName } from "../../components/ModelPicker.js";
import { extensionOf, useCrewFeatureEvent, useCrewView } from "../view.js";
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
  // One short state line under each choice, from what this computer reports.
  const status = (id: ComputerPlace): { text: string; tone: "ok" | "warn" } | null => {
    if (id !== "mac" && id !== "auto") return null;
    if (!current.permissions.supported) return { text: id === "mac" ? t("browser.screen.tab.notAvailable") : t("browser.screen.tab.sandboxOnly"), tone: "warn" };
    if (!current.settings.enabled) return { text: t("browser.screen.tab.offInSettings"), tone: "warn" };
    if (!macReady) return { text: t("browser.screen.tab.needsPermission"), tone: "warn" };
    return id === "mac" ? { text: t("browser.screen.tab.ready"), tone: "ok" } : null;
  };
  const shellOn = extensionOf<ComputerExtension>(bot, COMPUTER)?.shell !== false;
  return <>
    <section aria-label={t("browser.screen.tab.where", { name: bot.name })}>
      <h3>{t("browser.screen.tab.where", { name: bot.name })}</h3>
      <div className="screen-places" role="radiogroup" aria-label={t("browser.screen.tab.where", { name: bot.name })}>
        {places().map((entry) => <label key={entry.id} className="screen-place" data-checked={place === entry.id || undefined}>
          <input type="radio" name={`place-${bot.id}`} value={entry.id} checked={place === entry.id} onChange={() => void choose(entry.id)} />
          <span className="min-w-0 flex-1"><span className="block text-[13px] font-medium">{entry.title}</span><span className="block text-[11px] leading-4 text-muted">{entry.line}</span>
            {status(entry.id) && <span className="block text-[11px] leading-4" data-tone={status(entry.id)!.tone}>{status(entry.id)!.text}</span>}</span>
        </label>)}
      </div>
    </section>
    {pin?.by === "user" && <p className="screen-callout text-xs" role="note">{t("browser.screen.tab.pinned", { place: placeWord(pin.place) })}</p>}
    {place !== "off" && model?.vision === false && <div className="screen-callout text-xs" role="note">
      <span className="min-w-0 flex-1">{allowBlind ? t("browser.screen.tab.blindAllowed", { model: modelName(bot.model), name: bot.name }) : t("browser.screen.tab.blind", { model: modelName(bot.model), name: bot.name })}</span>
      <button type="button" className="button" onClick={() => void computerApi.setVisionOverride(bot.conversationId, !allowBlind).then(() => setAllowBlind(!allowBlind), (error: Error) => report(error.message))}>{allowBlind ? t("browser.screen.tab.withhold") : t("browser.screen.tab.allow")}</button>
    </div>}
    {(place === "mac" || place === "auto") && <section aria-label={t("browser.screen.tab.access")}>
      {!current.settings.enabled && <div className="screen-callout">
        <span className="min-w-0 flex-1 text-xs">{t("browser.screen.tab.offForApp")}</span>
        <button type="button" className="button" onClick={() => void computerApi.setSettings({ enabled: true }).then(setCurrent, (error: Error) => report(error.message))}>{t("browser.screen.tab.turnOn")}</button>
      </div>}
      {!macReady && <PermissionRows overview={current} changed={(next) => { setCurrent(next); void reload(); }} />}
    </section>}
    {(place === "sandbox" || place === "auto") && <SandboxPanel botId={bot.id} botName={bot.name} />}
    {(place === "mac" || place === "auto" || frames.length > 0) && <ScreenView overview={current} conversationId={bot.conversationId} frames={frames} botName={bot.name} botId={bot.id}
      chat={{ kind: "bot", id: bot.id }} canPoint={current.settings.enabled} displayId={extensionOf<ComputerExtension>(bot, COMPUTER)?.display ?? null} report={report} />}
    {(place === "mac" || place === "auto") && <ShowAndTell overview={current} conversationId={bot.conversationId} report={report} />}
    <LocalApps botId={bot.id} report={report} />
    <section aria-label={t("browser.screen.tab.accessTitle")}>
      <h3>{t("browser.screen.tab.accessTitle")}</h3>
      <label className="screen-switch-row">
        <span className="min-w-0 flex-1"><span className="block text-[12px] font-medium">{t("browser.screen.tab.shell")}</span><span className="block text-[11px] text-muted">{t("browser.screen.tab.shellLine")}</span></span>
        <input type="checkbox" role="switch" className="browser-access-switch" checked={shellOn} aria-label={t("browser.screen.tab.shellLabel", { name: bot.name })}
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
  </>;
}
