import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { BOT_BROWSER, type BotBrowserApi, type BrowserOverview, type CursorMark, type FrameRecord, type PaneState, type PanelState, type PanelTarget, type ScreencastFrame } from "../../../main/crew/browser/api.js";
import { crewFeature, useCrewFeatureEvent } from "../view.js";

export const browserApi = crewFeature<BotBrowserApi>(BOT_BROWSER);
export { BOT_BROWSER };

/** The app-wide browser settings, engine and shared profiles, kept fresh from host events. */
export function useBrowserOverview(): { overview: BrowserOverview | null; problem: string; set: (next: BrowserOverview) => void } {
  const [overview, setOverview] = useState<BrowserOverview | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => { void browserApi.overview().then(setOverview, (error: Error) => setProblem(error.message)); }, []);
  useCrewFeatureEvent(BOT_BROWSER, "overview", (payload) => setOverview(payload as BrowserOverview));
  return { overview, problem, set: setOverview };
}

/** A bot's browser panel: which browser, and its live state (tabs, control, cards). */
export function usePanelTarget(botId: string, roster: unknown): { target: PanelTarget | null; state: PanelState | null; reload: () => Promise<void>; problem: string } {
  const [target, setTarget] = useState<PanelTarget | null>(null);
  const [state, setState] = useState<PanelState | null>(null);
  const [problem, setProblem] = useState("");
  const reload = useCallback(async () => {
    try { setTarget(await browserApi.target(botId)); setProblem(""); }
    catch (error) { setProblem((error as Error).message); }
  }, [botId]);
  // The roster changes when the bot's choice or a profile changes.
  useEffect(() => { void reload(); }, [reload, roster]);
  useCrewFeatureEvent(BOT_BROWSER, "overview", () => void reload());
  const key = target?.key ?? null;
  useEffect(() => { setState(target?.state ?? null); }, [target]);
  useCrewFeatureEvent(BOT_BROWSER, "panel", (payload) => {
    const next = payload as PanelState;
    if (key && next.key === key) setState(next);
  });
  return { target, state, reload, problem };
}

/** The live picture of a browser, while `on`; null until the first frame. */
export function useScreencast(botId: string, key: string | null, on: boolean, fill: { width: number; height: number } | null): { frame: ScreencastFrame | null; state: PanelState | null; problem: string; retry: () => void } {
  const [frame, setFrame] = useState<ScreencastFrame | null>(null);
  const [state, setState] = useState<PanelState | null>(null);
  const [problem, setProblem] = useState("");
  const [attempt, setAttempt] = useState(0);
  const fillRef = useRef(fill);
  fillRef.current = fill;
  useEffect(() => {
    if (!on) { setFrame(null); return; }
    let live = true;
    void browserApi.watch(botId, true, fillRef.current ?? undefined).then((next) => { if (live) { setState(next); setProblem(""); } }, (error: Error) => { if (live) setProblem(error.message); });
    return () => { live = false; void browserApi.watch(botId, false).catch(() => {}); };
  }, [botId, on, attempt]);
  useCrewFeatureEvent(BOT_BROWSER, "frame", (payload) => {
    const next = payload as ScreencastFrame;
    if (on && key && next.key === key) setFrame(next);
  });
  return { frame, state, problem, retry: () => setAttempt((value) => value + 1) };
}

/** The bot's pointer, where it last acted; null once it fades. */
export function useCursor(key: string | null): CursorMark | null {
  const [mark, setMark] = useState<CursorMark | null>(null);
  useCrewFeatureEvent(BOT_BROWSER, "cursor", (payload) => { const next = payload as CursorMark; if (next.key === key) setMark(next); });
  useEffect(() => {
    if (!mark) return;
    const timer = setTimeout(() => setMark(null), 1600);
    return () => clearTimeout(timer);
  }, [mark]);
  return mark;
}

/** The browser step pictures of one chat, oldest first; new ones arrive as the bot acts. */
export function useSteps(conversationId: string | null): FrameRecord[] {
  const [steps, setSteps] = useState<FrameRecord[]>([]);
  useEffect(() => {
    setSteps([]);
    if (!conversationId) return;
    let live = true;
    void browserApi.steps(conversationId).then((list) => { if (live) setSteps(list); }, () => {});
    return () => { live = false; };
  }, [conversationId]);
  useCrewFeatureEvent(BOT_BROWSER, "step", (payload) => {
    const record = payload as FrameRecord;
    if (record.conversationId === conversationId) setSteps((list) => list.some((entry) => entry.id === record.id) ? list : [...list, record]);
  });
  return steps;
}

const urls = new Map<string, Promise<string>>();
/** A picture as a data URL, loaded once and kept for the next viewer. */
export function stepUrl(conversationId: string, id: string): Promise<string> {
  const key = `${conversationId}/${id}`;
  let request = urls.get(key);
  if (!request) {
    request = browserApi.step(conversationId, id);
    urls.set(key, request);
    request.catch(() => urls.delete(key));
    if (urls.size > 200) urls.delete(urls.keys().next().value!);
  }
  return request;
}
/** A step picture as a data URL, loaded once. */
export function useStepUrl(conversationId: string | null, id: string | null): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    setUrl(null);
    if (!conversationId || !id) return;
    let live = true;
    const request = stepUrl(conversationId, id);
    void request.then((value) => { if (live) setUrl(value); }, () => {});
    return () => { live = false; };
  }, [conversationId, id]);
  return url;
}

/** Which window-level browser view is open: one bot's browser filling the window, or a picture queue. */
export type BrowserOverlay =
  | { kind: "max"; botId: string }
  | { kind: "steps"; conversationId: string; frameId: string }
  | { kind: "point"; botId: string; conversationId: string; name: string };
let overlay: BrowserOverlay | null = null;
const listeners = new Set<() => void>();
const notify = () => { for (const listener of listeners) listener(); };
export const browserOverlay = {
  open(next: BrowserOverlay) { overlay = next; notify(); },
  close() { overlay = null; notify(); },
};
const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; };
export function useBrowserOverlay(): BrowserOverlay | null { return useSyncExternalStore(subscribe, () => overlay); }

/** The bots whose browser floats in its own always-on-top window. */
export function usePipBots(): string[] {
  const [bots, setBots] = useState<string[]>([]);
  useEffect(() => { void browserApi.pipOpen().then(setBots, () => {}); }, []);
  useCrewFeatureEvent(BOT_BROWSER, "pip", (payload) => setBots(Array.isArray(payload) ? payload.filter((id): id is string => typeof id === "string") : []));
  return bots;
}

/** The native page of a browser: what it shows, or the site that refused to be shown in a panel. */
export function usePaneState(key: string | null): PaneState | null {
  const [state, setState] = useState<PaneState | null>(null);
  useEffect(() => setState(null), [key]);
  useCrewFeatureEvent(BOT_BROWSER, "pane", (payload) => { const next = payload as PaneState; if (key && next.key === key) setState(next); });
  return state;
}

export const STEP_ID_PATTERN = /\bf-[a-z0-9]{6,16}-[a-f0-9]{8}\b/g;
export const stepIdsIn = (text: string | undefined): string[] => text?.match(STEP_ID_PATTERN) ?? [];
