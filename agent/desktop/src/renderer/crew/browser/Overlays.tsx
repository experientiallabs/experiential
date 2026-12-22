import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { X } from "lucide-react";
import { Button, IconButton } from "../../ui/index.js";
import { PictureViewer } from "../screen/PictureViewer.js";
import type { FrameRecord } from "../../../main/crew/browser/api.js";
import type { CrewBot } from "../../../shared.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";
import { addPagePick } from "./picks.js";
import { BrowserGate, LiveView } from "./LiveView.js";
import { browserApi, browserOverlay, stepUrl, useBrowserOverlay, useBrowserOverview, usePanelTarget, useSteps } from "./state.js";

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
      <IconButton label={t("browser.close")} icon={<X size={16} />} onClick={() => ref.current?.close()} /></header>
    <div className="bb-max-body"><Elsewhere bot={bot} /></div>
  </dialog>;
}

/** Every browser picture of a chat in the shared viewer, titled by its step. */
function StepQueue({ conversationId, frameId }: { conversationId: string; frameId: string }) {
  const steps = useSteps(conversationId);
  return <PictureViewer records={steps} start={frameId} load={(id) => stepUrl(conversationId, id)} onClose={() => browserOverlay.close()} />;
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
  // Box marks a part (the default); Pen draws on the picture, which can go with the message as a drawing.
  const [tool, setTool] = useState<"box" | "pen">("box");
  const [strokes, setStrokes] = useState<{ x: number; y: number }[][]>([]);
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
  /** The picture with the drawing on it, as a PNG (base64), at the picture's own size. */
  async function drawingPng(): Promise<string> {
    const picture = new Image();
    picture.src = capture!.dataUrl;
    await picture.decode();
    const canvas = document.createElement("canvas");
    canvas.width = capture!.width; canvas.height = capture!.height;
    const paint = canvas.getContext("2d")!;
    paint.drawImage(picture, 0, 0, canvas.width, canvas.height);
    paint.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--color-danger").trim() || "red";
    paint.lineWidth = Math.max(3, canvas.width / 300); paint.lineCap = "round"; paint.lineJoin = "round";
    for (const stroke of strokes) { paint.beginPath(); stroke.forEach((point, index) => index ? paint.lineTo(point.x, point.y) : paint.moveTo(point.x, point.y)); paint.stroke(); }
    const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob((value) => value ? resolve(value) : reject(new Error("unreadable")), "image/png"));
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let text = "";
    for (let index = 0; index < bytes.length; index += 0x8000) text += String.fromCharCode(...bytes.subarray(index, index + 0x8000));
    return btoa(text);
  }
  /** Puts the drawing in the bot's message box as a chip (a picture of its own the bot can view). */
  async function attachDrawing() {
    if (!capture || !strokes.length) return;
    setSending(true); setProblem("");
    try {
      const chat = { kind: "bot" as const, id: botId };
      const text = await browserApi.drawingNote(chat, capture.id, await drawingPng());
      addPagePick(chat, { spot: false, drawing: true, text });
      select(chat);
      ref.current?.close();
    } catch (error) { setProblem((error as Error).message); setSending(false); }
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
      <IconButton label={t("browser.close")} icon={<X size={16} />} onClick={() => ref.current?.close()} />
    </header>
    {capture && <div className="screen-draw-tools" role="toolbar" aria-label={t("browser.draw.tools")}>
      <Button size="sm" variant={tool === "box" ? "primary" : "ghost"} aria-pressed={tool === "box"} onClick={() => setTool("box")}>{t("browser.draw.box")}</Button>
      <Button size="sm" variant={tool === "pen" ? "primary" : "ghost"} aria-pressed={tool === "pen"} onClick={() => setTool("pen")}>{t("browser.draw.pen")}</Button>
      <span className="flex-1" />
      <Button size="sm" variant="ghost" disabled={!strokes.length} onClick={() => setStrokes((list) => list.slice(0, -1))}>{t("browser.draw.undo")}</Button>
      <Button size="sm" variant="ghost" disabled={!strokes.length} onClick={() => setStrokes([])}>{t("browser.draw.clear")}</Button>
      <Button size="sm" disabled={!strokes.length || sending} onClick={() => void attachDrawing()}>{t("browser.draw.attach")}</Button>
    </div>}
    <div className="screen-viewer-body">
      {capture ? <div className="screen-point" data-tool={tool} onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          start.current = toPage(event);
          if (tool === "pen") setStrokes((list) => [...list, [start.current!]]); else setRegion({ ...start.current, width: 0, height: 0 });
        }}
        onPointerMove={(event) => {
          if (!start.current) return;
          const at = toPage(event);
          if (tool === "pen") { setStrokes((list) => [...list.slice(0, -1), [...(list.at(-1) ?? []), at]]); return; }
          setRegion({ x: Math.min(at.x, start.current.x), y: Math.min(at.y, start.current.y), width: Math.abs(at.x - start.current.x), height: Math.abs(at.y - start.current.y) });
        }}
        onPointerUp={() => { start.current = null; }}>
        <img ref={image} src={capture.dataUrl} alt={t("browser.point.alt")} draggable={false} />
        {strokes.length > 0 && <svg className="screen-draw" viewBox={`0 0 ${capture.width} ${capture.height}`} aria-hidden="true">
          {strokes.map((stroke, index) => <polyline key={index} points={stroke.map((point) => `${point.x},${point.y}`).join(" ")} />)}
        </svg>}
        {region && <span className="screen-point-mark" data-spot={region.width < 4 && region.height < 4 || undefined}
          style={{ left: toView(region.x), top: toView(region.y), width: Math.max(toView(region.width), 10), height: Math.max(toView(region.height), 10) }} />}
      </div> : <span className="text-xs text-muted">{problem || t("browser.point.capturing")}</span>}
    </div>
    <form className="screen-point-ask" onSubmit={(event) => { event.preventDefault(); void ask(); }}>
      <input aria-label={t("browser.point.question")} placeholder={region ? t("browser.point.placeholder", { name }) : t("browser.point.hint")} value={question} autoFocus onChange={(event) => setQuestion(event.target.value)} />
      <Button disabled={!capture || sending} onClick={() => void pick()}>{t("browser.pick.add")}</Button>
      <Button type="submit" variant="primary" disabled={!capture || !question.trim() || sending}>{t("browser.point.ask")}</Button>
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
