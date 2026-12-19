import { useEffect, useRef, useState } from "react";
import { Crosshair, Eye, EyeOff, Hand, Maximize2 } from "lucide-react";
import { Button, IconButton, Select } from "../../ui/index.js";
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
          if (live) { console.warn("[computer] live preview failed", error); setProblem((error as Error).message); }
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
  // One line under the picture, only when it says something the picture does not.
  const status = mine ? `${botName}: ${mine.action}${mine.target ? ` · ${mine.target}` : ""}`
    : control.busy && !control.taken ? t("browser.screen.screen.busyOther", { busy: control.busy.botName, name: botName })
    : waiting && !control.taken ? t("browser.screen.screen.waiting", { name: botName })
    : watching && live.frame ? t("browser.screen.view.live", { time: clock(live.frame.at) })
    : latest ? `${latest.caption} · ${clock(latest.at)}` : "";
  const picture = watching && live.frame ? live.frame.dataUrl : latestUrl;
  return <section aria-label={t("browser.screen.view.screen")} className="screen-view">
    <div className="screen-view-head">
      <span className="screen-label">{overview.platform === "darwin" ? t("browser.screen.settings.thisMac") : t("browser.screen.screen.thisComputer")}</span>
      {overview.displays.length > 1 && <Select variant="chip" label={t("browser.screen.screen.display")} value={display?.id ?? null}
        options={overview.displays.map((entry) => ({ value: entry.id, label: entry.primary ? t("browser.screen.screen.main", { name: entry.name }) : entry.name }))}
        onChange={(id) => void computerApi.setDisplay(botId, id).catch((error: Error) => report(error.message))} />}
    </div>
    <div className="screen-frame" data-taken={control.taken || undefined} data-busy={mine ? true : undefined}>
      {picture ? <button type="button" className="screen-frame-open" aria-label={watching ? t("browser.screen.screen.watchFull") : t("browser.screen.screen.openPictures")}
        onClick={() => watching || !latest ? screenOverlay.open({ kind: "watch", displayId: display?.id ?? null }) : screenOverlay.open({ kind: "frames", conversationId, frameId: latest.id })}>
        <img src={picture} alt={watching ? t("browser.screen.view.liveAlt") : latest?.caption ?? t("browser.screen.view.screen")} />
      </button> : <span className="screen-frame-empty">{screenOk ? t("browser.screen.screen.noPicture") : t("browser.screen.screen.allow")}</span>}
    </div>
    {status && <p className="screen-status truncate" aria-live="polite" title={status}>{status}</p>}
    {live.problem && <p role="alert" className="screen-problem">{t("computer.screen.liveFailed")} <button type="button" className="screen-link" onClick={live.retry}>{t("browser.retry")}</button></p>}
    <div className="screen-toolbar">
      <Button size="sm" disabled={!screenOk} aria-pressed={watching} icon={watching ? <EyeOff size={13} /> : <Eye size={13} />} onClick={() => setWatching(!watching)}>
        {watching ? t("browser.screen.screen.stopWatching") : t("browser.screen.desktop.watch")}
      </Button>
      {control.taken ? <Button size="sm" className="screen-hand-back" icon={<Hand size={13} />} onClick={() => void computerApi.handBack()}>{t("browser.handBack")}</Button>
        : <Button size="sm" icon={<Hand size={13} />} onClick={() => void computerApi.take()}>{t("browser.takeControl")}</Button>}
      <span className="flex-1" />
      <IconButton label={t("browser.screen.view.point")} icon={<Crosshair size={14} />} disabled={!screenOk || !canPoint} onClick={() => screenOverlay.open({ kind: "point", conversationId, chat, name: botName, displayId: display?.id ?? null })} />
      <IconButton label={t("browser.screen.screen.watchFull")} icon={<Maximize2 size={14} />} disabled={!screenOk} onClick={() => screenOverlay.open({ kind: "watch", displayId: display?.id ?? null })} />
    </div>
  </section>;
}
