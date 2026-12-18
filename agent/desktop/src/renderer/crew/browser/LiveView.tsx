import { useEffect, useRef, useState, type ReactNode, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent, type WheelEvent as ReactWheelEvent } from "react";
import { Hand, Maximize2, Minimize2, Moon } from "lucide-react";
import type { BrowserInput, BrowserOverview, PanelState, PanelTarget } from "../../../main/crew/browser/api.js";
import type { CrewBot } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import { PageCards } from "./Cards.js";
import { MoreMenu, TypeDialog } from "./Menu.js";
import { ConfirmDialog, ImportDialog } from "./Profiles.js";
import { ExtensionsMenu, ImageMenu, NativeArea, type ImageMenuAt } from "./PageTools.js";
import { browserApi, browserOverlay, useBrowserOverlay, useCursor, usePaneState, usePipBots, useScreencast } from "./state.js";
import { AddressRow, TabStrip } from "./Toolbar.js";

export type LiveMode = "panel" | "max";

/** What the browser area shows before there is a page: off, not installed, starting, asleep or disconnected. */
export function BrowserGate({ bot, target, overview, children, report }: { bot: CrewBot; target: PanelTarget; overview: BrowserOverview; children: ReactNode; report: (problem: string) => void }) {
  const t = useT();
  const [busy, setBusy] = useState(false);
  const engine = overview.engine;
  if (!overview.settings.enabled) return <Empty title={t("browser.gate.off")} line={t("browser.gate.offLine")} />;
  if (!target.enabled) return <Empty title={t("browser.gate.botOff", { name: bot.name })} line={t("browser.gate.botOffLine")}
    action={<button type="button" className="button" onClick={() => void browserApi.setBot(bot.id, { enabled: true }).catch((error: Error) => report(error.message))}>{t("browser.gate.turnOn")}</button>} />;
  if (engine.state === "missing" || engine.state === "installing" || engine.state === "incomplete") {
    const incomplete = engine.state === "incomplete";
    return <Empty title={incomplete ? t("browser.gate.incomplete") : t("browser.gate.missing")}
      line={incomplete ? engine.problem : t("browser.gate.missingLine", { name: bot.name })}
      action={<button type="button" className="button" disabled={busy || engine.state === "installing"} onClick={() => { setBusy(true); void browserApi.install().catch((error: Error) => report(error.message)).finally(() => setBusy(false)); }}>
        {engine.state === "installing" || busy ? t("browser.installing") : incomplete ? t("browser.gate.retryInstall") : t("browser.gate.install")}
      </button>} />;
  }
  return <>{children}</>;
}

function Empty({ title, line, action, icon }: { title: string; line?: string; action?: ReactNode; icon?: ReactNode }) {
  return <div className="bb-empty" role="status">
    {icon}
    <strong>{title}</strong>
    {line && <span>{line}</span>}
    {action}
  </div>;
}

/** The control line: who has the browser, and Take control or Hand back. */
function ControlLine({ botId, botName, state, stale }: { botId: string; botName: string; state: PanelState | null; stale: boolean }) {
  const t = useT();
  const control = state?.control;
  const [taking, setTaking] = useState(false);
  const [problem, setProblem] = useState("");
  useEffect(() => { if (control?.state === "user") setTaking(false); }, [control?.state]);
  const running = state?.status === "running";
  async function take() {
    setTaking(true); setProblem("");
    try { await browserApi.take(botId); } catch { setProblem(t("browser.control.takeFailed")); setTaking(false); }
  }
  const status = !running || !control || control.state === "connecting" ? t("browser.control.connecting")
    : control.state === "user" ? t("browser.control.user")
    : control.state === "taking" ? t("browser.control.taking")
    : control.state === "waiting" ? t("browser.control.waiting", { name: control.botName ?? botName })
    : control.state === "bot" ? t("browser.control.bot", { name: control.botName ?? botName })
    : taking ? t("browser.control.taking") : t("browser.control.watching");
  const request = control?.request;
  return <div className="bb-control" data-state={control?.state ?? "connecting"}>
    {request && <div className="bb-request" role="alert">
      <span><strong>{t("browser.control.needs", { name: request.botName })}</strong> {request.reason}</span>
      <span className="bb-request-actions">{control?.state !== "user" ? <>
        <button type="button" className="button" onClick={() => void browserApi.declineRequest(botId, request.id)}>{t("browser.notNow")}</button>
        <button type="button" className="button primary" onClick={() => void take()}>{t("browser.takeControl")}</button>
      </> : <button type="button" className="button primary" onClick={() => void browserApi.handBack(botId)}>{t("browser.doneHandBack")}</button>}</span>
    </div>}
    <div className="bb-control-row">
      <span className="bb-control-status" role="status" aria-live="polite">{status}</span>
      {request ? null : control?.state === "user" ? <button type="button" className="button primary" onClick={() => void browserApi.handBack(botId)}><Hand size={13} aria-hidden />{t("browser.handBack")}</button>
        : control?.state === "taking" || control?.state === "waiting" ? <button type="button" className="button" onClick={() => void browserApi.handBack(botId)}>{t("common.cancel")}</button>
        : <button type="button" className="button" disabled={!running || taking || control?.state === "connecting"} onClick={() => void take()}><Hand size={13} aria-hidden />{t("browser.takeControl")}</button>}
    </div>
    {control?.state === "user" && <p className="bb-note">{control.kept ? t("browser.control.kept", { name: botName }) : t("browser.control.returns")}</p>}
    {stale && <p className="bb-note bb-warn" role="alert">{t("browser.control.stale", { name: control?.botName ?? botName })}</p>}
    {problem && <p className="bb-problem" role="alert">{problem}</p>}
  </div>;
}

/** The bot's browser, live: tabs, address bar, the page (input goes to it while you hold it), its cards and the control line. */
export function LiveView({ bot, target, state, mode, native, report }: { bot: CrewBot; target: PanelTarget; state: PanelState | null; mode: LiveMode; native: boolean; report: (problem: string) => void }) {
  const t = useT();
  const stage = useRef<HTMLDivElement>(null);
  const frameBox = useRef<HTMLDivElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const address = useRef<HTMLInputElement>(null);
  const [fill, setFill] = useState<{ width: number; height: number } | null>(null);
  const cast = useScreencast(bot.id, target.key, true, fill);
  const current = state ?? cast.state;
  const cursor = useCursor(target.key);
  const [stale, setStale] = useState(false);
  const [slow, setSlow] = useState(false);
  const [inputProblem, setInputProblem] = useState("");
  const [engaged, setEngaged] = useState(false);
  const [focused, setFocused] = useState(false);
  const [dialog, setDialog] = useState<"text" | "secret" | "import" | "restart" | null>(null);
  const overlay = useBrowserOverlay();
  const pipBots = usePipBots();
  const pane = usePaneState(target.key);
  const [imageMenu, setImageMenu] = useState<ImageMenuAt | null>(null);
  const [notice, setNotice] = useState("");
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const pending = useRef(0);
  const moving = useRef<BrowserInput | null>(null);
  const frame = cast.frame;
  const holds = current?.control.state === "user";
  const running = current?.status === "running";

  useEffect(() => { if (!stale) return; const timer = setTimeout(() => setStale(false), 4000); return () => clearTimeout(timer); }, [stale]);
  useEffect(() => { if (!inputProblem) return; const timer = setTimeout(() => setInputProblem(""), 4000); return () => clearTimeout(timer); }, [inputProblem]);
  useEffect(() => { if (!notice) return; const timer = setTimeout(() => setNotice(""), 3000); return () => clearTimeout(timer); }, [notice]);
  // The Fill page size follows the panel.
  useEffect(() => {
    const element = stage.current;
    if (!element) return;
    let timer: ReturnType<typeof setTimeout>;
    const observer = new ResizeObserver(() => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        const width = Math.round(element.clientWidth);
        const height = Math.round(mode === "panel" ? width * 0.625 : element.clientHeight);
        if (width > 0 && height > 0) setFill({ width, height });
      }, 250);
    });
    observer.observe(element);
    return () => { observer.disconnect(); clearTimeout(timer); };
  }, [mode]);
  useEffect(() => { if (fill && current?.size === "fill") void browserApi.setSize(bot.id, "fill", fill).catch(() => {}); }, [fill, current?.size, bot.id]);

  const outcome = (result: "ok" | "stale") => { if (result === "stale") setStale(true); };
  const command = (work: () => Promise<"ok" | "stale">) => work().then(outcome, (error: Error) => report(error.message));
  /** Input goes in order; a pointer move waiting to be sent is replaced by the newest one. */
  function send(event: BrowserInput) {
    if (event.type === "move") {
      const waiting = moving.current !== null;
      moving.current = event;
      if (waiting) return;
    }
    pending.current++;
    if (pending.current > 12) setSlow(true);
    queue.current = queue.current.then(async () => {
      const next = event.type === "move" ? moving.current : event;
      if (event.type === "move") moving.current = null;
      if (!next) return;
      const started = Date.now();
      const result = await browserApi.input(bot.id, next).catch((error: Error) => { setInputProblem(error.message); return "ok" as const; });
      if (Date.now() - started > 3000) setSlow(true);
      outcome(result);
    }).finally(() => { pending.current--; if (pending.current === 0) setSlow(false); });
  }
  const pagePoint = (event: { clientX: number; clientY: number }) => {
    const box = image.current?.getBoundingClientRect();
    if (!box || !frame) return null;
    return { x: Math.max(0, Math.min(frame.width, (event.clientX - box.left) * frame.width / box.width)), y: Math.max(0, Math.min(frame.height, (event.clientY - box.top) * frame.height / box.height)) };
  };
  const button = (value: number): "left" | "middle" | "right" => value === 1 ? "middle" : value === 2 ? "right" : "left";
  function pointer(event: ReactPointerEvent, type: "down" | "up" | "move") {
    const at = pagePoint(event);
    if (!at) return;
    if (type === "move" && !holds && event.buttons === 0) return;
    if (type === "down") { event.currentTarget.setPointerCapture(event.pointerId); frameBox.current?.focus(); setEngaged(true); }
    send({ type, ...at, ...(type === "move" ? {} : { button: button(event.button), clicks: Math.max(1, Math.min(3, event.detail || 1)) }) });
  }
  const wheel = useRef({ dx: 0, dy: 0, timer: 0 as unknown as ReturnType<typeof setTimeout> | 0 });
  function onWheel(event: ReactWheelEvent) {
    const at = pagePoint(event);
    if (!at || (!holds && !engaged)) return;
    wheel.current.dx += event.deltaX;
    wheel.current.dy += event.deltaY;
    if (wheel.current.timer) return;
    wheel.current.timer = setTimeout(() => { const { dx, dy } = wheel.current; wheel.current = { dx: 0, dy: 0, timer: 0 }; send({ type: "wheel", ...at, dx, dy }); }, 50);
  }
  function key(event: ReactKeyboardEvent, type: "keydown" | "keyup") {
    if (event.key === "Escape" && event.shiftKey) { event.preventDefault(); address.current?.focus(); return; }
    // Until the page is engaged, Tab moves through the app as usual.
    if (!engaged && (event.key === "Tab" || event.key === "Shift")) return;
    if (event.nativeEvent.isComposing || event.key === "Process" || event.key === "Unidentified" || event.key === "Dead") return;
    event.preventDefault();
    setEngaged(true);
    send({ type, key: event.key });
  }

  async function fullScreen() {
    try { await stage.current?.requestFullscreen(); } catch { report(t("browser.live.fullScreenFailed")); }
  }
  const maximized = overlay?.kind === "max" && overlay.botId === bot.id;
  const popped = pipBots.includes(bot.id);
  const actions = {
    typeText: () => setDialog("text"), typeSecret: () => setDialog("secret"), importSignIn: () => setDialog("import"), restart: () => setDialog("restart"),
    point: () => browserOverlay.open({ kind: "point", botId: bot.id, conversationId: bot.conversationId, name: bot.name }),
    popOut: { open: popped, toggle: () => void browserApi.pip(bot.id, !popped).catch((error: Error) => report(error.message)) },
    maximize: { open: maximized, toggle: () => maximized ? browserOverlay.close() : browserOverlay.open({ kind: "max", botId: bot.id }) },
    fullScreen: () => void fullScreen(),
    reconnect: () => { void browserApi.reconnect(bot.id).then(() => cast.retry(), (error: Error) => report(error.message)); },
    exportSteps: () => { void browserApi.exportSteps(bot.conversationId).catch((error: Error) => report(error.message)); },
    setSize: (size: PanelState["size"]) => void browserApi.setSize(bot.id, size, fill ?? undefined).catch((error: Error) => report(error.message)),
  };

  /** Right click on a picture of the page: the image there (found in the page, not on this computer) and its menu. */
  async function openImageMenu(event: { clientX: number; clientY: number }) {
    const at = pagePoint(event);
    if (!at) return;
    const found = await browserApi.imageAt(bot.id, at.x, at.y).catch(() => null);
    if (found) setImageMenu({ ...found, x: event.clientX, y: event.clientY });
  }
  const activeUrl = current?.tabs.find((tab) => tab.active)?.url ?? "";
  const refused = native && !!activeUrl && pane?.refused === activeUrl;
  const showNative = native && running && /^https?:\/\//i.test(activeUrl) && !refused;

  const status = current?.status;
  const surface = status === "asleep" ? <Empty icon={<Moon size={16} aria-hidden />} title={t("browser.live.asleep")}
      action={<button type="button" className="button" onClick={() => void browserApi.open(bot.id).then(() => cast.retry(), (error: Error) => report(error.message))}>{t("browser.live.openAgain")}</button>} />
    : status === "crashed" ? <Empty title={t("browser.live.crashed")} line={current?.problem ?? t("browser.live.crashedLine")}
      action={<button type="button" className="button" onClick={actions.reconnect}>{t("browser.live.reconnect")}</button>} />
    : status !== "running" ? <Empty title={t("browser.live.starting")} />
    : showNative ? <NativeArea botId={bot.id} mode={mode} label={t("browser.live.native", { title: target.title })} />
    : !frame ? <Empty title={t("browser.live.opening")} />
    : <div ref={frameBox} className="bb-frame" tabIndex={0} aria-label={t("browser.live.page", { title: target.title })}
        onPointerDown={(event) => pointer(event, "down")} onPointerUp={(event) => pointer(event, "up")} onPointerMove={(event) => pointer(event, "move")}
        onWheel={onWheel} onContextMenu={(event) => { event.preventDefault(); void openImageMenu(event); }} onKeyDown={(event) => key(event, "keydown")} onKeyUp={(event) => key(event, "keyup")}
        onPaste={(event) => { const text = event.clipboardData.getData("text/plain"); if (text) { event.preventDefault(); send({ type: "text", text }); } }}
        onFocus={() => setFocused(true)} onBlur={() => { setFocused(false); setEngaged(false); }}>
        <img ref={image} src={`data:image/jpeg;base64,${frame.data}`} alt={t("browser.live.alt", { title: current?.tabs.find((tab) => tab.active)?.title || t("browser.newTab") })} draggable={false} />
        {cursor && image.current && <span className="bb-cursor" aria-hidden style={{ left: `${cursor.x / frame.width * 100}%`, top: `${cursor.y / frame.height * 100}%` }} />}
      </div>;

  return <section className="bb-live" data-mode={mode} aria-label={t("browser.live.label")}>
    <TabStrip tabs={current?.tabs ?? []} disabled={!running} select={(id) => command(() => browserApi.selectTab(bot.id, id))} close={(id) => command(() => browserApi.closeTab(bot.id, id))} add={() => command(() => browserApi.newTab(bot.id))} />
    <AddressRow state={current} inputRef={address} disabled={!running} history={(action) => command(() => browserApi.history(bot.id, action))}
      go={async (text) => outcome(await browserApi.address(bot.id, text))}>
      {mode === "panel" ? <button type="button" className="icon-button bb-tool" aria-label={t("browser.live.maximize")} title={t("browser.live.maximizeShort")} onClick={actions.maximize.toggle}><Maximize2 size={13} /></button>
        : <button type="button" className="icon-button bb-tool" aria-label={t("browser.live.restore")} title={t("browser.live.restore")} onClick={() => browserOverlay.close()}><Minimize2 size={13} /></button>}
      <ExtensionsMenu botId={bot.id} disabled={!running} report={report} />
      <MoreMenu botId={bot.id} state={current} holds={holds} actions={actions} />
    </AddressRow>
    {refused && <p className="bb-note" role="status">{t("browser.live.framing")}</p>}
    <div ref={stage} className="bb-stage" data-holds={holds || undefined} data-bot={current?.control.state === "bot" || undefined}>
      {surface}
      {current && mode !== "panel" && <PageCards botId={bot.id} cards={current.cards} />}
    </div>
    {current && mode === "panel" && <PageCards botId={bot.id} cards={current.cards} />}
    {focused && engaged && <p className="bb-note">{t("browser.live.keys")}</p>}
    {(slow || inputProblem) && <p className="bb-note bb-warn" role="alert" title={inputProblem || undefined}>{t("browser.live.slow")}</p>}
    {cast.problem && <p className="bb-problem" role="alert">{cast.problem} <button type="button" className="screen-link" onClick={cast.retry}>{t("browser.retry")}</button></p>}
    <ControlLine botId={bot.id} botName={bot.name} state={current} stale={stale} />
    {notice && <p className="bb-note" role="status">{notice}</p>}
    {imageMenu && <ImageMenu at={imageMenu} close={() => setImageMenu(null)} run={(action) => {
      setImageMenu(null);
      void browserApi.image(bot.id, imageMenu.src, action).then(() => { if (action === "copy") setNotice(t("browser.live.copiedImage")); }, (error: Error) => report(error.message));
    }} />}
    {(dialog === "text" || dialog === "secret") && <TypeDialog secret={dialog === "secret"} close={() => setDialog(null)}
      send={async (text) => outcome(await (dialog === "secret" ? browserApi.typeSecret(bot.id, text) : browserApi.typeText(bot.id, text)))} />}
    {dialog === "import" && <ImportDialog botId={bot.id} botName={bot.name} close={() => setDialog(null)} />}
    {dialog === "restart" && <ConfirmDialog title={t("browser.live.restartTitle")} line={t("browser.live.restartLine")} confirm={t("browser.live.restartConfirm")}
      close={() => setDialog(null)} run={async () => { await browserApi.restart(bot.id); cast.retry(); }} />}
  </section>;
}
