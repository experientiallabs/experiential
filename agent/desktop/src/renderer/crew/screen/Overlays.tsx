import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { ChevronLeft, ChevronRight, Hand, X } from "lucide-react";
import type { ComputerControlState, FrameRecord, PointRegion } from "../../../main/crew/computer/api.js";
import { t, useT } from "../locales/use-locale.js";
import { useLivePreview } from "./ScreenView.js";
import { clock, computerApi, screenOverlay, useComputer, useFrameUrl, useFrames, useScreenOverlay } from "./state.js";

/** A modal `<dialog>` that opens as soon as it mounts and closes the overlay on Escape. */
function useModal() {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
  }, []);
  return ref;
}

/** Every picture of a chat, one at a time: arrows step through them, Escape closes. */
function FrameQueue({ conversationId, frameId }: { conversationId: string; frameId: string }) {
  const t = useT();
  const frames = useFrames(conversationId);
  const [current, setCurrent] = useState(frameId);
  const index = frames.findIndex((frame) => frame.id === current);
  const frame: FrameRecord | undefined = frames[index];
  const url = useFrameUrl(conversationId, frame?.id ?? null);
  const ref = useModal();
  const step = (by: number) => { const next = frames[index + by]; if (next) setCurrent(next.id); };
  return <dialog ref={ref} className="screen-dialog screen-viewer" aria-label={t("browser.screen.view.pictures")} onClose={() => screenOverlay.close()}
    onKeyDown={(event) => { if (event.key === "ArrowLeft") { event.preventDefault(); step(-1); } if (event.key === "ArrowRight") { event.preventDefault(); step(1); } }}>
    <header>
      <strong className="min-w-0 flex-1 truncate">{frame?.caption ?? t("browser.screen.view.picture")}</strong>
      {frame && <span className="text-xs text-muted">{t("browser.overlay.position", { index: index + 1, total: frames.length, time: clock(frame.at) })}</span>}
      <button type="button" className="icon-button" aria-label={t("browser.screen.view.previous")} disabled={index <= 0} onClick={() => step(-1)}><ChevronLeft size={16} /></button>
      <button type="button" className="icon-button" aria-label={t("browser.screen.view.next")} disabled={index < 0 || index >= frames.length - 1} onClick={() => step(1)}><ChevronRight size={16} /></button>
      <button type="button" className="icon-button" aria-label={t("browser.close")} onClick={() => ref.current?.close()}><X size={16} /></button>
    </header>
    <div className="screen-viewer-body">{url ? <img src={url} alt={frame?.caption ?? t("browser.screen.view.screen")} /> : <span className="text-xs text-muted">{t("browser.loading")}</span>}</div>
    {frames.length > 1 && <div className="screen-strip" role="list" aria-label={t("browser.screen.view.all")}>
      {frames.map((entry) => <Thumb key={entry.id} conversationId={conversationId} frame={entry} current={entry.id === current} pick={() => setCurrent(entry.id)} />)}
    </div>}
  </dialog>;
}
function Thumb({ conversationId, frame, current, pick }: { conversationId: string; frame: FrameRecord; current: boolean; pick: () => void }) {
  const url = useFrameUrl(conversationId, frame.id);
  return <button type="button" role="listitem" className="screen-thumb" aria-current={current || undefined} aria-label={`${frame.caption}, ${clock(frame.at)}`} onClick={pick}>
    {url && <img src={url} alt="" />}
  </button>;
}

/** The live screen, filling the window (watch only). */
function Watch({ displayId }: { displayId: string | null }) {
  const t = useT();
  const ref = useModal();
  const live = useLivePreview(true, displayId);
  const { overview } = useComputer();
  const taken = overview?.control.taken === true;
  return <dialog ref={ref} className="screen-dialog screen-viewer" aria-label={t("browser.screen.view.watching")} onClose={() => screenOverlay.close()}>
    <header>
      <strong className="flex-1">{taken ? t("browser.screen.view.youHave") : t("browser.screen.view.watching")}</strong>
      {live.frame && <span className="text-xs text-muted">{t("browser.screen.view.live", { time: clock(live.frame.at) })}</span>}
      {taken ? <button type="button" className="button" onClick={() => void computerApi.handBack()}><Hand size={13} aria-hidden />{t("browser.handBack")}</button>
        : <button type="button" className="button" onClick={() => void computerApi.take()}><Hand size={13} aria-hidden />{t("browser.takeControl")}</button>}
      <button type="button" className="icon-button" aria-label={t("browser.close")} onClick={() => ref.current?.close()}><X size={16} /></button>
    </header>
    <div className="screen-viewer-body">{live.frame ? <img src={live.frame.dataUrl} alt={t("browser.screen.view.liveAlt")} /> : <span className="text-xs text-muted">{live.problem || t("browser.screen.view.starting")}</span>}</div>
  </dialog>;
}

/** Point and ask: capture the screen, drag over the part you mean (or click a spot), and ask the bot about it. */
function PointAndAsk({ conversationId, chat, name, displayId }: { conversationId: string; chat: { kind: "bot" | "channel"; id: string }; name: string; displayId: string | null }) {
  const t = useT();
  const ref = useModal();
  const [capture, setCapture] = useState<(FrameRecord & { dataUrl: string }) | null>(null);
  const [problem, setProblem] = useState("");
  const [region, setRegion] = useState<PointRegion | null>(null);
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState(false);
  const start = useRef<{ x: number; y: number } | null>(null);
  const image = useRef<HTMLImageElement>(null);
  useEffect(() => { void computerApi.pointCapture(conversationId, displayId).then(setCapture, (error: Error) => setProblem(error.message)); }, [conversationId, displayId]);
  const toFrame = (event: ReactPointerEvent) => {
    const box = image.current!.getBoundingClientRect();
    const scale = capture!.width / box.width;
    return { x: Math.max(0, Math.min(capture!.width, (event.clientX - box.left) * scale)), y: Math.max(0, Math.min(capture!.height, (event.clientY - box.top) * scale)) };
  };
  const toView = (value: number) => image.current && capture ? value * image.current.getBoundingClientRect().width / capture.width : 0;
  async function ask() {
    if (!capture || !question.trim()) return;
    setSending(true); setProblem("");
    try { await computerApi.ask(chat, capture.id, region, question); ref.current?.close(); }
    catch (error) { setProblem((error as Error).message); setSending(false); }
  }
  return <dialog ref={ref} className="screen-dialog screen-viewer" aria-label={t("browser.screen.view.point")} onClose={() => screenOverlay.close()}>
    <header>
      <strong className="flex-1">{t("browser.screen.view.pointTitle", { name })}</strong>
      <span className="text-xs text-muted">{region ? region.width < 4 && region.height < 4 ? t("browser.point.spot") : t("browser.point.area") : t("browser.point.hint")}</span>
      <button type="button" className="icon-button" aria-label={t("browser.close")} onClick={() => ref.current?.close()}><X size={16} /></button>
    </header>
    <div className="screen-viewer-body">
      {capture ? <div className="screen-point" onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); start.current = toFrame(event); setRegion({ ...start.current, width: 0, height: 0 }); }}
        onPointerMove={(event) => { if (!start.current) return; const at = toFrame(event); setRegion({ x: Math.min(at.x, start.current.x), y: Math.min(at.y, start.current.y), width: Math.abs(at.x - start.current.x), height: Math.abs(at.y - start.current.y) }); }}
        onPointerUp={() => { start.current = null; }}>
        <img ref={image} src={capture.dataUrl} alt={t("browser.screen.view.yourScreen")} draggable={false} />
        {region && <span className="screen-point-mark" data-spot={region.width < 4 && region.height < 4 || undefined}
          style={{ left: toView(region.x), top: toView(region.y), width: Math.max(toView(region.width), 10), height: Math.max(toView(region.height), 10) }} />}
      </div> : <span className="text-xs text-muted">{problem || t("browser.screen.view.capturing")}</span>}
    </div>
    <form className="screen-point-ask" onSubmit={(event) => { event.preventDefault(); void ask(); }}>
      <input aria-label={t("browser.point.question")} placeholder={t("browser.point.placeholder", { name })} value={question} autoFocus onChange={(event) => setQuestion(event.target.value)} />
      <button type="submit" className="button primary" disabled={!capture || !question.trim() || sending}>{t("browser.point.ask")}</button>
    </form>
    {problem && capture && <p role="alert" className="px-4 pb-3 text-xs text-danger">{problem}</p>}
  </dialog>;
}

/** Whichever screen view is open. */
export function ScreenOverlayHost() {
  const overlay = useScreenOverlay();
  if (!overlay) return null;
  switch (overlay.kind) {
    case "frames": return <FrameQueue key={overlay.frameId} conversationId={overlay.conversationId} frameId={overlay.frameId} />;
    case "watch": return <Watch displayId={overlay.displayId ?? null} />;
    case "point": return <PointAndAsk key={overlay.conversationId} conversationId={overlay.conversationId} chat={overlay.chat} name={overlay.name} displayId={overlay.displayId ?? null} />;
  }
}

const handOffKeys = { sign_in: "browser.screen.handOff.signIn", check: "browser.screen.handOff.check", payment: "browser.screen.handOff.payment", approval: "browser.screen.handOff.approval", other: "browser.screen.handOff.other" } as const;

/** While the user has the screen: a bar that says so, with Hand back. And any bot's request to take over. */
export function ControlBar() {
  useT();
  const { overview } = useComputer();
  const control: ComputerControlState | undefined = overview?.control;
  if (!control || (!control.taken && !control.handOffs.length)) return null;
  const request = control.handOffs[0];
  return <div className="screen-control-bar" role="status" aria-label={t("browser.screen.bar.label")}>
    <Hand size={14} aria-hidden />
    {request ? <span className="min-w-0 flex-1 truncate"><strong>{t(handOffKeys[request.kind ?? "other"])}</strong> {request.botName}: {request.reason}</span>
      : <span className="min-w-0 flex-1 truncate">{t("browser.screen.bar.taken")}</span>}
    {request && !control.taken && <>
      <button type="button" className="button" onClick={() => void computerApi.declineHandOff(request.id)}>{t("browser.notNow")}</button>
      <button type="button" className="button primary" onClick={() => void computerApi.take()}>{t("browser.screen.bar.takeOver")}</button>
    </>}
    {request && control.taken && <button type="button" className="button primary" onClick={() => void computerApi.completeHandOff(request.id)}>{t("browser.doneHandBack")}</button>}
    {!request && <button type="button" className="button primary" onClick={() => void computerApi.handBack()}>{t("browser.handBack")}</button>}
  </div>;
}
