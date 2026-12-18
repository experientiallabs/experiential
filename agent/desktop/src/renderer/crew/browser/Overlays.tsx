import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import type { FrameRecord } from "../../../main/crew/browser/api.js";
import type { CrewBot } from "../../../shared.js";
import { useCrewView } from "../view.js";
import { clock } from "../screen/state.js";
import { BrowserGate, LiveView } from "./LiveView.js";
import { browserApi, browserOverlay, useBrowserOverlay, useBrowserOverview, useFloating, usePanelTarget, useStepUrl, useSteps } from "./state.js";

function useModal() {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { if (ref.current && !ref.current.open) ref.current.showModal(); }, []);
  return ref;
}

/** A bot's browser in another place than its panel: filling the window, or floating. */
function Elsewhere({ bot, mode }: { bot: CrewBot; mode: "max" | "pip" }) {
  const view = useCrewView();
  const { overview } = useBrowserOverview();
  const { target, state } = usePanelTarget(bot.id, view.roster);
  if (!overview || !target) return null;
  return <BrowserGate bot={bot} target={target} overview={overview} report={view.report}>
    <LiveView bot={bot} target={target} state={state} mode={mode} report={view.report} />
  </BrowserGate>;
}

function Maximized({ bot }: { bot: CrewBot }) {
  const ref = useModal();
  return <dialog ref={ref} className="screen-dialog bb-max" aria-label={`${bot.name}'s browser`} onClose={() => browserOverlay.close()}
    onCancel={(event) => { if ((event.target as HTMLElement).closest?.(".bb-frame")) event.preventDefault(); }}>
    <header><strong className="min-w-0 flex-1 truncate">{bot.name}'s browser</strong>
      <button type="button" className="icon-button" aria-label="Close" onClick={() => ref.current?.close()}><X size={16} /></button></header>
    <div className="bb-max-body"><Elsewhere bot={bot} mode="max" /></div>
  </dialog>;
}

/** A small floating view of the browser over the app, movable by its top edge. */
function Floating({ bot }: { bot: CrewBot }) {
  const [at, setAt] = useState<{ right: number; bottom: number }>({ right: 16, bottom: 16 });
  const drag = useRef<{ x: number; y: number; right: number; bottom: number } | null>(null);
  const move = (event: ReactPointerEvent) => {
    if (!drag.current) return;
    setAt({ right: Math.max(0, drag.current.right - (event.clientX - drag.current.x)), bottom: Math.max(0, drag.current.bottom - (event.clientY - drag.current.y)) });
  };
  return <aside className="bb-pip" aria-label={`${bot.name}'s browser, floating`} style={{ right: at.right, bottom: at.bottom }}>
    <div className="bb-pip-grip" onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); drag.current = { x: event.clientX, y: event.clientY, ...at }; }}
      onPointerMove={move} onPointerUp={() => { drag.current = null; }}>{bot.name}'s browser</div>
    <Elsewhere bot={bot} mode="pip" />
  </aside>;
}

/** Every browser picture of a chat, one at a time; arrows step through them. */
function StepQueue({ conversationId, frameId }: { conversationId: string; frameId: string }) {
  const steps = useSteps(conversationId);
  const [current, setCurrent] = useState(frameId);
  const index = steps.findIndex((entry) => entry.id === current);
  const record: FrameRecord | undefined = steps[index];
  const url = useStepUrl(conversationId, record?.id ?? null);
  const ref = useModal();
  const step = (by: number) => { const next = steps[index + by]; if (next) setCurrent(next.id); };
  return <dialog ref={ref} className="screen-dialog screen-viewer" aria-label="Browser steps" onClose={() => browserOverlay.close()}
    onKeyDown={(event) => { if (event.key === "ArrowLeft") { event.preventDefault(); step(-1); } if (event.key === "ArrowRight") { event.preventDefault(); step(1); } }}>
    <header>
      <strong className="min-w-0 flex-1 truncate">{record?.caption ?? "Step"}</strong>
      {record && <span className="text-xs text-muted">{index + 1} of {steps.length} · {clock(record.at)}</span>}
      <button type="button" className="icon-button" aria-label="Previous step" disabled={index <= 0} onClick={() => step(-1)}><ChevronLeft size={16} /></button>
      <button type="button" className="icon-button" aria-label="Next step" disabled={index < 0 || index >= steps.length - 1} onClick={() => step(1)}><ChevronRight size={16} /></button>
      <button type="button" className="icon-button" aria-label="Close" onClick={() => ref.current?.close()}><X size={16} /></button>
    </header>
    <div className="screen-viewer-body">{url ? <img src={url} alt={record?.caption ?? "Browser step"} /> : <span className="text-xs text-muted">Loading...</span>}</div>
  </dialog>;
}

/** Point at page: a picture of the page now; drag over a part (or click a spot) and ask the bot about it. */
function PointAtPage({ botId, name }: { botId: string; name: string }) {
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
  return <dialog ref={ref} className="screen-dialog screen-viewer" aria-label="Point at page" onClose={() => browserOverlay.close()}>
    <header>
      <strong className="flex-1">Point at the page and ask {name}</strong>
      <span className="text-xs text-muted">{region ? region.width < 4 && region.height < 4 ? "A spot" : "An area" : "Drag over a part, or click a spot"}</span>
      <button type="button" className="icon-button" aria-label="Close" onClick={() => ref.current?.close()}><X size={16} /></button>
    </header>
    <div className="screen-viewer-body">
      {capture ? <div className="screen-point" onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); start.current = toPage(event); setRegion({ ...start.current, width: 0, height: 0 }); }}
        onPointerMove={(event) => { if (!start.current) return; const at = toPage(event); setRegion({ x: Math.min(at.x, start.current.x), y: Math.min(at.y, start.current.y), width: Math.abs(at.x - start.current.x), height: Math.abs(at.y - start.current.y) }); }}
        onPointerUp={() => { start.current = null; }}>
        <img ref={image} src={capture.dataUrl} alt="The page" draggable={false} />
        {region && <span className="screen-point-mark" data-spot={region.width < 4 && region.height < 4 || undefined}
          style={{ left: toView(region.x), top: toView(region.y), width: Math.max(toView(region.width), 10), height: Math.max(toView(region.height), 10) }} />}
      </div> : <span className="text-xs text-muted">{problem || "Capturing the page..."}</span>}
    </div>
    <form className="screen-point-ask" onSubmit={(event) => { event.preventDefault(); void ask(); }}>
      <input aria-label="Question" placeholder={`Ask ${name} about this`} value={question} autoFocus onChange={(event) => setQuestion(event.target.value)} />
      <button type="submit" className="button primary" disabled={!capture || !question.trim() || sending}>Ask</button>
    </form>
    {problem && capture && <p role="alert" className="px-4 pb-3 text-xs text-danger">{problem}</p>}
  </dialog>;
}

/** Whichever window-level browser view is open, and the floating view. */
export function BrowserOverlayHost() {
  const overlay = useBrowserOverlay();
  const floating = useFloating();
  const { roster } = useCrewView();
  const botOf = (id: string) => roster.bots.find((bot) => bot.id === id);
  const floatingBot = floating ? botOf(floating) : undefined;
  let main = null;
  if (overlay?.kind === "max") { const bot = botOf(overlay.botId); if (bot) main = <Maximized key={bot.id} bot={bot} />; }
  else if (overlay?.kind === "steps") main = <StepQueue key={overlay.frameId} conversationId={overlay.conversationId} frameId={overlay.frameId} />;
  else if (overlay?.kind === "point") main = <PointAtPage key={overlay.botId} botId={overlay.botId} name={overlay.name} />;
  return <>{main}{floatingBot && !(overlay?.kind === "max" && overlay.botId === floatingBot.id) && <Floating key={floatingBot.id} bot={floatingBot} />}</>;
}
