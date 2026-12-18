import { useEffect, useState } from "react";
import { Circle, Play, Square } from "lucide-react";
import type { ComputerOverview } from "../../../main/crew/computer/api.js";
import { useT } from "../locales/use-locale.js";
import { useCrewFeatureEvent } from "../view.js";
import { COMPUTER, computerApi } from "./state.js";

/** Show and tell from the app: record what you do on the screen (with your voice, if on) for this bot. */
export function ShowAndTell({ overview, conversationId, report }: { overview: ComputerOverview; conversationId: string; report: (problem: string) => void }) {
  const t = useT();
  const [recording, setRecording] = useState(false);
  const [videos, setVideos] = useState<{ name: string }[]>([]);
  const [request, setRequest] = useState("");
  const [narration, setNarration] = useState(overview.settings.narration);
  useEffect(() => setNarration(overview.settings.narration), [overview.settings.narration]);
  const loadVideos = () => void computerApi.recordings(conversationId).then(setVideos, () => setVideos([]));
  useEffect(() => { void computerApi.recording().then(setRecording, () => {}); loadVideos(); }, [conversationId]);
  useCrewFeatureEvent(COMPUTER, "recording", (payload) => setRecording(payload === true));
  useCrewFeatureEvent(COMPUTER, "recordings", loadVideos);
  const screenOk = overview.permissions.supported && overview.permissions.screen === "granted";
  async function toggle() {
    try { if (recording) { await computerApi.stopRecording(request); setRequest(""); } else await computerApi.startRecording(); }
    catch (error) { report((error as Error).message); }
  }
  return <section aria-label={t("browser.screen.settings.showTell")}>
    <h3>{t("browser.screen.settings.showTell")}</h3>
    <div className="screen-actions">
      <button type="button" className={recording ? "button primary" : "button"} disabled={!screenOk || !overview.settings.enabled} onClick={() => void toggle()}>
        {recording ? <Square size={12} aria-hidden /> : <Circle size={12} aria-hidden />}{recording ? t("browser.screen.show.stop") : t("browser.screen.show.record")}
      </button>
      <label className="screen-check"><input type="checkbox" checked={narration} disabled={recording}
        onChange={(event) => { const on = event.target.checked; setNarration(on); void computerApi.setSettings({ narration: on }).catch((error: Error) => { setNarration(!on); report(error.message); }); }} />{t("browser.screen.show.voice")}</label>
    </div>
    {recording && <input className="screen-request" aria-label={t("browser.screen.show.requestLabel")} placeholder={t("browser.screen.show.requestPlaceholder")} value={request} onChange={(event) => setRequest(event.target.value)} />}
    {videos.length > 0 && <ul className="screen-routines">{videos.slice(0, 5).map((video) => <li className="screen-routine" key={video.name}>
      <span className="min-w-0 flex-1 truncate font-mono text-[11px]">{video.name}</span>
      <button type="button" className="button" aria-label={t("browser.screen.show.playName", { name: video.name })} onClick={() => void computerApi.openRecording(conversationId, video.name).catch((error: Error) => report(error.message))}><Play size={12} aria-hidden />{t("browser.screen.show.play")}</button>
    </li>)}</ul>}
  </section>;
}
