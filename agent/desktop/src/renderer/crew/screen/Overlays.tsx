import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { Hand, X } from "lucide-react";
import { Button, IconButton } from "../../ui/index.js";
import type { FrameRecord, PointRegion } from "../../../main/crew/computer/api.js";
import { useT } from "../locales/use-locale.js";
import { PictureViewer } from "./PictureViewer.js";
import { useLivePreview } from "./ScreenView.js";
import { clock, computerApi, frameUrl, screenOverlay, useComputer, useFrames, useScreenOverlay } from "./state.js";

/** A modal `<dialog>` that opens as soon as it mounts and closes the overlay on Escape. */
function useModal() {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
  }, []);
  return ref;
}

/** Every picture of a chat in the shared viewer, starting at the one asked for. */
function FrameQueue({ conversationId, frameId }: { conversationId: string; frameId: string }) {
  const frames = useFrames(conversationId);
  return <PictureViewer records={frames} start={frameId} load={(id) => frameUrl(conversationId, id)} onClose={() => screenOverlay.close()} />;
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
      {taken ? <Button size="sm" icon={<Hand size={13} />} onClick={() => void computerApi.handBack()}>{t("browser.handBack")}</Button>
        : <Button size="sm" icon={<Hand size={13} />} onClick={() => void computerApi.take()}>{t("browser.takeControl")}</Button>}
      <IconButton label={t("browser.close")} icon={<X size={16} />} onClick={() => ref.current?.close()} />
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
  /** The picture goes with the next message as a chip; more can be added before it is sent. */
  async function add() {
    if (!capture) return;
    setSending(true); setProblem("");
    try { await computerApi.addPoint(chat, capture.id, region); ref.current?.close(); }
    catch (error) { setProblem((error as Error).message); setSending(false); }
  }
  async function ask() {
    if (!capture || !question.trim()) return;
    setSending(true); setProblem("");
    try { await computerApi.ask(chat, capture.id, region, question); ref.current?.close(); }
    catch (error) { setProblem((error as Error).message); setSending(false); }
  }
  return <dialog ref={ref} className="screen-dialog screen-viewer" aria-label={t("browser.screen.view.point")} onClose={() => screenOverlay.close()}>
    <header>
      <strong className="flex-1">{t("browser.screen.view.pointTitle", { name })}</strong>
      <IconButton label={t("browser.close")} icon={<X size={16} />} onClick={() => ref.current?.close()} />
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
      <input aria-label={t("browser.point.question")} placeholder={region ? t("browser.point.placeholder", { name }) : t("browser.point.hint")} value={question} autoFocus onChange={(event) => setQuestion(event.target.value)} />
      <Button type="button" disabled={!capture || sending} onClick={() => void add()}>{t("computer.point.add")}</Button>
      <Button type="submit" variant="primary" disabled={!capture || !question.trim() || sending}>{t("browser.point.ask")}</Button>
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

