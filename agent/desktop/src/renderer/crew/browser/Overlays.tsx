import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import type { FrameRecord } from "../../../main/crew/browser/api.js";
import type { CrewBot } from "../../../shared.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";
import { addPagePick } from "./picks.js";
import { clock } from "../screen/state.js";
import { BrowserGate, LiveView } from "./LiveView.js";
import { browserApi, browserOverlay, useBrowserOverlay, useBrowserOverview, usePanelTarget, useStepUrl, useSteps } from "./state.js";

function useModal() {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { if (ref.current && !ref.current.open) ref.current.showModal(); }, []);
  return ref;
}

/** A bot's browser filling the window. */
function Elsewhere({ bot }: { bot: CrewBot }) {
  const view = useCrewView();
  const { overview } = useBrowserOverview();
  const { target, state } = usePanelTarget(bot.id, view.roster);
  if (!overview || !target) return null;
  return <BrowserGate bot={bot} target={target} overview={overview} report={view.report}>
    <LiveView bot={bot} target={target} state={state} mode="max" native={overview.settings.nativePages} report={view.report} />
  </BrowserGate>;
}

function Maximized({ bot }: { bot: CrewBot }) {
  const t = useT();
  const ref = useModal();
  return <dialog ref={ref} className="screen-dialog bb-max" aria-label={t("browser.overlay.title", { name: bot.name })} onClose={() => browserOverlay.close()}
    onCancel={(event) => { if ((event.target as HTMLElement).closest?.(".bb-frame")) event.preventDefault(); }}>
    <header><strong className="min-w-0 flex-1 truncate">{t("browser.overlay.title", { name: bot.name })}</strong>
      <button type="button" className="icon-button" aria-label={t("browser.close")} onClick={() => ref.current?.close()}><X size={16} /></button></header>
    <div className="bb-max-body"><Elsewhere bot={bot} /></div>
  </dialog>;
}

/** Every browser picture of a chat, one at a time; arrows step through them. */
function StepQueue({ conversationId, frameId }: { conversationId: string; frameId: string }) {
  const t = useT();
  const steps = useSteps(conversationId);
  const [current, setCurrent] = useState(frameId);
  const index = steps.findIndex((entry) => entry.id === current);
  const record: FrameRecord | undefined = steps[index];
  const url = useStepUrl(conversationId, record?.id ?? null);
  const ref = useModal();
  const step = (by: number) => { const next = steps[index + by]; if (next) setCurrent(next.id); };
  return <dialog ref={ref} className="screen-dialog screen-viewer" aria-label={t("browser.overlay.steps")} onClose={() => browserOverlay.close()}
    onKeyDown={(event) => { if (event.key === "ArrowLeft") { event.preventDefault(); step(-1); } if (event.key === "ArrowRight") { event.preventDefault(); step(1); } }}>
    <header>
      <strong className="min-w-0 flex-1 truncate">{record?.caption ?? t("browser.overlay.step")}</strong>
      {record && <span className="text-xs text-muted">{t("browser.overlay.position", { index: index + 1, total: steps.length, time: clock(record.at) })}</span>}
      <button type="button" className="icon-button" aria-label={t("browser.overlay.previousStep")} disabled={index <= 0} onClick={() => step(-1)}><ChevronLeft size={16} /></button>
      <button type="button" className="icon-button" aria-label={t("browser.overlay.nextStep")} disabled={index < 0 || index >= steps.length - 1} onClick={() => step(1)}><ChevronRight size={16} /></button>
      <button type="button" className="icon-button" aria-label={t("browser.close")} onClick={() => ref.current?.close()}><X size={16} /></button>
    </header>
    <div className="screen-viewer-body">{url ? <img src={url} alt={record?.caption ?? t("browser.overlay.stepAlt")} /> : <span className="text-xs text-muted">{t("browser.loading")}</span>}</div>
  </dialog>;
}

/** Point at page: a picture of the page now; drag over a part (or click a spot) and ask the bot about it. */
function PointAtPage({ botId, name, select }: { botId: string; name: string; select: (chat: { kind: "bot"; id: string }) => void }) {
  const t = useT();
  const ref = useModal();
  const [capture, setCapture] = useState<(FrameRecord & { dataUrl: string }) | null>(null);
  const [problem, setProblem] = useState("");
  const [region, setRegion] = useState<{ x: number; y: number; width: number; height: number } | null>(null);
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState(false);
  const start = useRef<{ x: number; y: number } | null>(null);
  const image = useRef<HTMLImageElement>(null);
  useEffect(() => { void browserApi.pointCapture(botId).then(setCapture, (error: Error) => setProblem(error.message)); }, [botId]);
  const toPage = (event: ReactPointerEvent) => {
    const box = image.current!.getBoundingClientRect();
    const scale = capture!.width / box.width;
    return { x: Math.max(0, Math.min(capture!.width, (event.clientX - box.left) * scale)), y: Math.max(0, Math.min(capture!.height, (event.clientY - box.top) * scale)) };
  };
  const toView = (value: number) => image.current && capture ? value * image.current.getBoundingClientRect().width / capture.width : 0;
  async function ask() {
    if (!capture || !question.trim()) return;
    setSending(true); setProblem("");
    try { await browserApi.ask({ kind: "bot", id: botId }, capture.id, region, question); ref.current?.close(); }
    catch (error) { setProblem((error as Error).message); setSending(false); }
  }
  /** Keeps the pick as a chip in the bot's message box instead of asking now. */
  async function pick() {
    if (!capture) return;
    setSending(true); setProblem("");
    try {
      const chat = { kind: "bot" as const, id: botId };
      const text = await browserApi.pointNote(chat, capture.id, region);
      addPagePick(chat, { spot: !region || (region.width < 4 && region.height < 4), text });
      select(chat);
      ref.current?.close();
    } catch (error) { setProblem((error as Error).message); setSending(false); }
  }
  return <dialog ref={ref} className="screen-dialog screen-viewer" aria-label={t("browser.point.label")} onClose={() => browserOverlay.close()}>
    <header>
      <strong className="flex-1">{t("browser.point.title", { name })}</strong>
      <span className="text-xs text-muted">{region ? region.width < 4 && region.height < 4 ? t("browser.point.spot") : t("browser.point.area") : t("browser.point.hint")}</span>
      <button type="button" className="icon-button" aria-label={t("browser.close")} onClick={() => ref.current?.close()}><X size={16} /></button>
    </header>
    <div className="screen-viewer-body">
      {capture ? <div className="screen-point" onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); start.current = toPage(event); setRegion({ ...start.current, width: 0, height: 0 }); }}
        onPointerMove={(event) => { if (!start.current) return; const at = toPage(event); setRegion({ x: Math.min(at.x, start.current.x), y: Math.min(at.y, start.current.y), width: Math.abs(at.x - start.current.x), height: Math.abs(at.y - start.current.y) }); }}
        onPointerUp={() => { start.current = null; }}>
        <img ref={image} src={capture.dataUrl} alt={t("browser.point.alt")} draggable={false} />
        {region && <span className="screen-point-mark" data-spot={region.width < 4 && region.height < 4 || undefined}
          style={{ left: toView(region.x), top: toView(region.y), width: Math.max(toView(region.width), 10), height: Math.max(toView(region.height), 10) }} />}
      </div> : <span className="text-xs text-muted">{problem || t("browser.point.capturing")}</span>}
    </div>
    <form className="screen-point-ask" onSubmit={(event) => { event.preventDefault(); void ask(); }}>
      <input aria-label={t("browser.point.question")} placeholder={t("browser.point.placeholder", { name })} value={question} autoFocus onChange={(event) => setQuestion(event.target.value)} />
      <button type="button" className="button" disabled={!capture || sending} onClick={() => void pick()}>{t("browser.pick.add")}</button>
      <button type="submit" className="button primary" disabled={!capture || !question.trim() || sending}>{t("browser.point.ask")}</button>
    </form>
    {problem && capture && <p role="alert" className="px-4 pb-3 text-xs text-danger">{problem}</p>}
  </dialog>;
}

/** Whichever window-level browser view is open. */
export function BrowserOverlayHost() {
  const overlay = useBrowserOverlay();
  const { roster, select } = useCrewView();
  const botOf = (id: string) => roster.bots.find((bot) => bot.id === id);
  let main = null;
  if (overlay?.kind === "max") { const bot = botOf(overlay.botId); if (bot) main = <Maximized key={bot.id} bot={bot} />; }
  else if (overlay?.kind === "steps") main = <StepQueue key={overlay.frameId} conversationId={overlay.conversationId} frameId={overlay.frameId} />;
  else if (overlay?.kind === "point") main = <PointAtPage key={overlay.botId} botId={overlay.botId} name={overlay.name} select={select} />;
  return main;
}
