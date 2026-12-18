import { useEffect, useState } from "react";
import type { ActivityEntry, ComputerExtension, ComputerPlace } from "../../../main/crew/computer/api.js";
import type { CrewBot } from "../../../shared.js";
import { useModelName } from "../../components/ModelPicker.js";
import { extensionOf, useCrewFeatureEvent, useCrewView } from "../view.js";
import { PermissionRows } from "./PermissionRows.js";
import { LocalApps } from "./LocalApps.js";
import { ShowAndTell } from "./ShowAndTell.js";
import { SandboxPanel } from "./SandboxPanel.js";
import { placeWords, usePin } from "./PlaceChip.js";
import { SavedStepsList } from "./SavedSteps.js";
import { ScreenRoutines } from "./Routines.js";
import { ScreenView } from "./ScreenView.js";
import { clock, COMPUTER, computerApi, useComputer, useFrames } from "./state.js";

export const placeOf = (bot: CrewBot | undefined): ComputerPlace => extensionOf<ComputerExtension>(bot, COMPUTER)?.place ?? "off";

const places: { id: ComputerPlace; title: string; line: string }[] = [
  { id: "off", title: "No computer", line: "Files, the shell, connectors and the browser only" },
  { id: "auto", title: "Let it choose", line: "This Mac or its private sandbox, per conversation" },
  { id: "mac", title: "This Mac", line: "Sees and uses your screen; asks before each kind of action" },
  { id: "sandbox", title: "Private sandbox", line: "An isolated Linux container on this Mac" },
];
const outcomeWords: Record<ActivityEntry["outcome"], string> = { done: "", failed: "Failed", stopped: "Stopped", paused: "Paused for you" };

/** A bot's Screen tab: where it works, the screen and its controls, and its recent computer actions. */
export function ScreenTab({ bot, report }: { bot: CrewBot; report: (problem: string) => void }) {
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
  if (!current) return <p className="text-xs text-muted">{problem || "Loading..."}</p>;
  const macReady = current.permissions.supported && current.permissions.screen === "granted" && current.permissions.accessibility;
  // One short state line under each choice, from what this computer reports.
  const status = (id: ComputerPlace): { text: string; tone: "ok" | "warn" } | null => {
    if (id !== "mac" && id !== "auto") return null;
    if (!current.permissions.supported) return { text: id === "mac" ? "Not available on this computer" : "Only its private sandbox here", tone: "warn" };
    if (!current.settings.enabled) return { text: "Computer use is off in Settings", tone: "warn" };
    if (!macReady) return { text: "Needs your permission", tone: "warn" };
    return id === "mac" ? { text: "Ready", tone: "ok" } : null;
  };
  const shellOn = extensionOf<ComputerExtension>(bot, COMPUTER)?.shell !== false;
  return <>
    <section aria-label={`Where ${bot.name} works`}>
      <h3>Where {bot.name} works</h3>
      <div className="screen-places" role="radiogroup" aria-label={`Where ${bot.name} works`}>
        {places.map((entry) => <label key={entry.id} className="screen-place" data-checked={place === entry.id || undefined}>
          <input type="radio" name={`place-${bot.id}`} value={entry.id} checked={place === entry.id} onChange={() => void choose(entry.id)} />
          <span className="min-w-0 flex-1"><span className="block text-[13px] font-medium">{entry.title}</span><span className="block text-[11px] leading-4 text-muted">{entry.line}</span>
            {status(entry.id) && <span className="block text-[11px] leading-4" data-tone={status(entry.id)!.tone}>{status(entry.id)!.text}</span>}</span>
        </label>)}
      </div>
    </section>
    {pin?.by === "user" && <p className="screen-callout text-xs" role="note">This chat is pinned to {placeWords[pin.place]}. Change it below the message box.</p>}
    {place !== "off" && model?.vision === false && <div className="screen-callout text-xs" role="note">
      <span className="min-w-0 flex-1">{allowBlind ? `${modelName(bot.model)} can't see pictures; ${bot.name} still gets the screen tools in this chat.` : `${modelName(bot.model)} can't see pictures, so ${bot.name} gets no screen tools. Choose a model that can in Edit.`}</span>
      <button type="button" className="button" onClick={() => void computerApi.setVisionOverride(bot.conversationId, !allowBlind).then(() => setAllowBlind(!allowBlind), (error: Error) => report(error.message))}>{allowBlind ? "Withhold again" : "Allow in this chat"}</button>
    </div>}
    {(place === "mac" || place === "auto") && <section aria-label="Computer access">
      {!current.settings.enabled && <div className="screen-callout">
        <span className="min-w-0 flex-1 text-xs">Computer use is off for the app.</span>
        <button type="button" className="button" onClick={() => void computerApi.setSettings({ enabled: true }).then(setCurrent, (error: Error) => report(error.message))}>Turn on</button>
      </div>}
      {!macReady && <PermissionRows overview={current} changed={(next) => { setCurrent(next); void reload(); }} />}
    </section>}
    {(place === "sandbox" || place === "auto") && <SandboxPanel botId={bot.id} botName={bot.name} />}
    {(place === "mac" || place === "auto" || frames.length > 0) && <ScreenView overview={current} conversationId={bot.conversationId} frames={frames} botName={bot.name} botId={bot.id}
      chat={{ kind: "bot", id: bot.id }} canPoint={current.settings.enabled} displayId={extensionOf<ComputerExtension>(bot, COMPUTER)?.display ?? null} report={report} />}
    {(place === "mac" || place === "auto") && <ShowAndTell overview={current} conversationId={bot.conversationId} report={report} />}
    <LocalApps botId={bot.id} report={report} />
    <section aria-label="Access">
      <h3>Access</h3>
      <label className="screen-switch-row">
        <span className="min-w-0 flex-1"><span className="block text-[12px] font-medium">Shell commands</span><span className="block text-[11px] text-muted">Run commands in its folder on this computer</span></span>
        <input type="checkbox" role="switch" className="browser-access-switch" checked={shellOn} aria-label={`Let ${bot.name} run shell commands`}
          onChange={(event) => void computerApi.setShell(bot.id, event.target.checked).catch((error: Error) => report(error.message))} />
      </label>
    </section>
    {(place === "mac" || place === "auto") && current.settings.savedSteps && <SavedStepsList botId={bot.id} report={report} />}
    {place !== "off" && <ScreenRoutines bot={bot} place={place} pin={pin} />}
    {activity.length > 0 && <section aria-label="Recent computer actions">
      <h3>Recent actions</h3>
      <ol className="screen-activity">{activity.map((entry) => <li key={entry.id}>
        <span className="min-w-0 flex-1 truncate">{entry.action}{entry.target ? <span className="text-muted"> · {entry.target}</span> : null}</span>
        {outcomeWords[entry.outcome] && <span className="text-muted" data-outcome={entry.outcome}>{outcomeWords[entry.outcome]}</span>}
        <time className="text-muted">{clock(entry.at)}</time>
      </li>)}</ol>
    </section>}
  </>;
}
