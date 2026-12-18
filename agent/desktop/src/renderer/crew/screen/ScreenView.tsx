import { useEffect, useRef, useState } from "react";
import { Crosshair, Eye, EyeOff, Hand, Maximize2, MonitorOff } from "lucide-react";
import type { ComputerOverview, FrameRecord, PreviewFrame } from "../../../main/crew/computer/api.js";
import { useT } from "../locales/use-locale.js";
import { clock, computerApi, screenOverlay, useFrameUrl } from "./state.js";

const LIVE_INTERVAL_MS = 1000;

/** Polls a small live picture while `on` and the window is visible; unchanged pictures cost nothing to show. */
export function useLivePreview(on: boolean, displayId: string | null = null): { frame: PreviewFrame | null; problem: string; retry: () => void } {
  const [frame, setFrame] = useState<PreviewFrame | null>(null);
  const [problem, setProblem] = useState("");
  const [attempt, setAttempt] = useState(0);
  const hash = useRef<string | null>(null);
  useEffect(() => {
    if (!on) { setFrame(null); hash.current = null; return; }
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      if (!live) return;
      if (document.visibilityState === "visible") {
        try {
          const next = await computerApi.preview(hash.current, displayId);
          if (!live) return;
          if (next) { hash.current = next.hash; setFrame(next); }
          setProblem("");
        } catch (error) {
          if (live) setProblem((error as Error).message);
          return;
        }
      }
      timer = setTimeout(() => void tick(), LIVE_INTERVAL_MS);
    };
    void tick();
    return () => { live = false; clearTimeout(timer); };
  }, [on, attempt, displayId]);
  return { frame, problem, retry: () => setAttempt((value) => value + 1) };
}

/** The screen: the live picture while watching, else the latest picture the bot took, and the controls over it. */
export function ScreenView({ overview, conversationId, frames, botName, botId, chat, canPoint, displayId, report }: {
  overview: ComputerOverview; conversationId: string; frames: FrameRecord[]; botName: string; botId: string;
  chat: { kind: "bot" | "channel"; id: string }; canPoint: boolean; displayId: string | null; report: (problem: string) => void;
}) {
  const t = useT();
  const [watching, setWatching] = useState(false);
  const display = overview.displays.find((entry) => entry.id === displayId) ?? overview.displays.find((entry) => entry.primary) ?? null;
  const live = useLivePreview(watching, display?.id ?? null);
  const latest = frames.at(-1) ?? null;
  const latestUrl = useFrameUrl(conversationId, latest?.id ?? null);
  const { control } = overview;
  const screenOk = overview.permissions.supported && overview.permissions.screen === "granted";
  const mine = control.busy?.botId === botId ? control.busy : null;
  const waiting = control.waiting.find((entry) => entry.botId === botId);
  const status = control.taken ? t("browser.screen.bar.taken")
    : mine ? `${botName}: ${mine.action}${mine.target ? ` · ${mine.target}` : ""}`
    : control.busy ? t("browser.screen.screen.busyOther", { busy: control.busy.botName, name: botName })
    : waiting ? t("browser.screen.screen.waiting", { name: botName })
    : watching && live.frame ? t("browser.screen.view.live", { time: clock(live.frame.at) })
    : latest ? `${latest.caption} · ${clock(latest.at)}` : t("browser.screen.screen.never", { name: botName });
  const picture = watching && live.frame ? live.frame.dataUrl : latestUrl;
  return <section aria-label={t("browser.screen.view.screen")} className="screen-view">
    <span className="screen-label">{overview.platform === "darwin" ? t("browser.screen.settings.thisMac") : t("browser.screen.screen.thisComputer")}</span>
    {overview.displays.length > 1 && <label className="screen-display">
      <span>{t("browser.screen.screen.display")}</span>
      <select value={display?.id ?? ""} onChange={(event) => void computerApi.setDisplay(botId, event.target.value).catch((error: Error) => report(error.message))}>
        {overview.displays.map((entry) => <option key={entry.id} value={entry.id}>{entry.primary ? t("browser.screen.screen.main", { name: entry.name }) : entry.name}</option>)}
      </select>
    </label>}
    <div className="screen-frame" data-taken={control.taken || undefined} data-busy={mine ? true : undefined}>
      {picture ? <button type="button" className="screen-frame-open" aria-label={watching ? t("browser.screen.screen.watchFull") : t("browser.screen.screen.openPictures")}
        onClick={() => watching || !latest ? screenOverlay.open({ kind: "watch", displayId: display?.id ?? null }) : screenOverlay.open({ kind: "frames", conversationId, frameId: latest.id })}>
        <img src={picture} alt={watching ? t("browser.screen.view.liveAlt") : latest?.caption ?? t("browser.screen.view.screen")} />
      </button> : <span className="screen-frame-empty"><MonitorOff size={18} aria-hidden />{screenOk ? t("browser.screen.screen.noPicture") : t("browser.screen.screen.allow")}</span>}
    </div>
    <p className="screen-status" aria-live="polite">{status}</p>
    {live.problem && <p role="alert" className="screen-problem">{live.problem} <button type="button" className="screen-link" onClick={live.retry}>{t("browser.retry")}</button></p>}
    <div className="screen-actions">
      <button type="button" className="button" disabled={!screenOk} aria-pressed={watching} onClick={() => setWatching(!watching)}>
        {watching ? <EyeOff size={13} aria-hidden /> : <Eye size={13} aria-hidden />}{watching ? t("browser.screen.screen.stopWatching") : t("browser.screen.desktop.watch")}
      </button>
      {control.taken ? <button type="button" className="button primary screen-hand-back" onClick={() => void computerApi.handBack()}><Hand size={13} aria-hidden />{t("browser.handBack")}</button>
        : <button type="button" className="button" onClick={() => void computerApi.take()}><Hand size={13} aria-hidden />{t("browser.takeControl")}</button>}
      <button type="button" className="button" disabled={!screenOk || !canPoint} onClick={() => screenOverlay.open({ kind: "point", conversationId, chat, name: botName, displayId: display?.id ?? null })}><Crosshair size={13} aria-hidden />{t("browser.screen.view.point")}</button>
      <button type="button" className="icon-button" aria-label={t("browser.screen.screen.watchFull")} title={t("browser.screen.screen.watchFull")} disabled={!screenOk} onClick={() => screenOverlay.open({ kind: "watch", displayId: display?.id ?? null })}><Maximize2 size={14} /></button>
    </div>
  </section>;
}
