import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { TourState } from "../../../../main/crew-features/inbox/index.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useShellStatus } from "../shell/api.js";
import { closeSettingsSheet, inbox, tourRequests } from "./store.js";
import { calloutPlace, moveTour, shouldStartTour, visibleSteps, type TourPosition } from "./tour-steps.js";

type Box = { top: number; left: number; width: number; height: number };
const PAD = 6;

/** Follows an element's box as the window resizes or the element moves. */
function useBox(element: Element | null): Box | null {
  const [box, setBox] = useState<Box | null>(null);
  useLayoutEffect(() => {
    if (!element) { setBox(null); return; }
    const measure = () => {
      const rect = element.getBoundingClientRect();
      setBox((current) => current && current.top === rect.top && current.left === rect.left && current.width === rect.width && current.height === rect.height
        ? current : { top: rect.top, left: rect.left, width: rect.width, height: rect.height });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    window.addEventListener("resize", measure);
    return () => { observer.disconnect(); window.removeEventListener("resize", measure); };
  }, [element]);
  return box;
}

/** Starts the tour once (after onboarding, with a bot), and again when the person asks for it. */
export function TourHost({ view }: { view: CrewView }) {
  const { status } = useShellStatus();
  const [state, setState] = useState<TourState | null>(null);
  const [position, setPosition] = useState<TourPosition | null>(null);
  const requests = tourRequests.use();
  const handled = useRef(0);
  useEffect(() => { void inbox.tour().then(setState, () => {}); }, []);
  const start = useCallback(() => {
    const steps = visibleSteps(document);
    if (steps.length) setPosition({ steps, index: 0 });
  }, []);
  // A replay from Help starts at once, whatever the saved state says.
  useEffect(() => {
    if (requests === handled.current) return;
    handled.current = requests;
    closeSettingsSheet();
    const timer = setTimeout(start, 250);
    return () => clearTimeout(timer);
  }, [requests, start]);
  const ready = !!state && !!status && !position && shouldStartTour({ done: state.done, disabled: state.disabled, onboardingNeeded: status.onboarding.needed,
    bots: view.roster.bots.length, chatOpen: !!view.selected, dialogOpen: false });
  useEffect(() => {
    if (!ready) return;
    // Wait for the window to settle and for any dialog (a bot editor, onboarding) to close.
    const timer = setInterval(() => {
      if (document.querySelector("dialog[open]")) return;
      clearInterval(timer);
      start();
    }, 600);
    return () => clearInterval(timer);
  }, [ready, start]);
  const finish = () => {
    setPosition(null);
    setState((current) => current && { ...current, done: true });
    void inbox.finishTour().catch(() => {});
  };
  return <>
    {position && <Spotlight position={position} move={(next) => next ? setPosition(next) : finish()} skip={finish} />}
    {state && !state.disabled && state.done && !position && <FirstHint view={view} state={state} hinted={(botId) => setState((current) => current && { ...current, hinted: [...current.hinted, botId] })} />}
  </>;
}

function Spotlight({ position, move, skip }: { position: TourPosition; move: (next: TourPosition | null) => void; skip: () => void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const callout = useRef<HTMLDivElement>(null);
  const primary = useRef<HTMLButtonElement>(null);
  const step = position.steps[position.index]!;
  const [target, setTarget] = useState<Element | null>(null);
  useLayoutEffect(() => { setTarget(step.find(document)); }, [step]);
  const box = useBox(target);
  const [place, setPlace] = useState<{ top: number; left: number } | null>(null);
  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal();
    return () => { if (element?.open) element.close(); };
  }, []);
  useLayoutEffect(() => {
    if (!box || !callout.current) return;
    const size = callout.current.getBoundingClientRect();
    setPlace(calloutPlace({ top: box.top - PAD, left: box.left - PAD, width: box.width + PAD * 2, height: box.height + PAD * 2 },
      { width: size.width, height: size.height }, { width: window.innerWidth, height: window.innerHeight }));
  }, [box, step]);
  useEffect(() => { primary.current?.focus(); }, [step]);
  const lastStep = position.index === position.steps.length - 1;
  return <dialog ref={dialog} className="inbox-tour" aria-labelledby="inbox-tour-text" data-step={step.id}
    onCancel={(event) => { event.preventDefault(); skip(); }}>
    {box && <div className="inbox-tour-hole" aria-hidden="true"
      style={{ top: box.top - PAD, left: box.left - PAD, width: box.width + PAD * 2, height: box.height + PAD * 2 }} />}
    <div ref={callout} className="inbox-callout" role="group" aria-label={t("tour.label")}
      style={place ? { top: place.top, left: place.left } : { visibility: "hidden" }}>
      <p id="inbox-tour-text">{t(step.text)}</p>
      <div className="inbox-callout-actions">
        <span className="inbox-callout-count">{t("tour.step", { current: position.index + 1, total: position.steps.length })}</span>
        <button type="button" className="inbox-text-button" onClick={skip}>{t("tour.skip")}</button>
        {position.index > 0 && <button type="button" className="button" onClick={() => move(moveTour(position, "back"))}>{t("tour.back")}</button>}
        <button ref={primary} type="button" className="button inbox-primary" onClick={() => move(moveTour(position, "next"))}>{lastStep ? t("tour.done") : t("tour.next")}</button>
      </div>
    </div>
  </dialog>;
}

/** The first time a bot's empty chat opens: one hint on the message box, once per bot. */
function FirstHint({ view, state, hinted }: { view: CrewView; state: TourState; hinted: (botId: string) => void }) {
  const t = useT();
  const bot = view.bot;
  const show = !!bot && view.selected?.kind === "bot" && view.turns.length === 0 && !state.hinted.includes(bot.id);
  const [target, setTarget] = useState<Element | null>(null);
  useEffect(() => {
    if (!show) { setTarget(null); return; }
    // Wait a beat: the composer mounts with the chat, and a dialog may still be closing.
    const timer = setTimeout(() => { if (!document.querySelector("dialog[open]")) setTarget(document.querySelector("main textarea")?.parentElement ?? null); }, 400);
    return () => clearTimeout(timer);
  }, [show, bot?.id]);
  const box = useBox(show ? target : null);
  const dismiss = useCallback(() => {
    if (!bot) return;
    hinted(bot.id);
    void inbox.hinted(bot.id).catch(() => {});
  }, [bot?.id, hinted]);
  useEffect(() => {
    if (!box) return;
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") dismiss(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [box, dismiss]);
  // Sending the first message answers the hint.
  useEffect(() => { if (box && view.turns.length > 0) dismiss(); }, [view.turns.length]);
  if (!show || !box || !bot) return null;
  return <div className="inbox-callout inbox-hint" role="note" aria-label={t("tour.hintLabel")}
    style={{ bottom: window.innerHeight - box.top + 10, left: box.left }}>
    <p>{t("tour.hint", { name: bot.name })}</p>
    <div className="inbox-callout-actions"><button type="button" className="button" onClick={dismiss}>{t("tour.hintDismiss")}</button></div>
  </div>;
}
