import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import type { ComputerApi, ComputerControlState, ComputerOverview, FrameRecord } from "../../../main/crew/computer/api.js";
import { crewFeature, useCrewFeatureEvent } from "../view.js";
import { refreshMessageMenus } from "../slots/message-menu.js";

export const computerApi = crewFeature<ComputerApi>("computer");
export const COMPUTER = "computer";

/**
 * Whether "Repeat computer tasks without AI" is on, for code that is not a component (the reply
 * menu's "Save these steps"). Unknown until first read; kept fresh by `useSavedStepsSetting`.
 */
let savedSteps: boolean | null = null;
let savedStepsRead: Promise<void> | null = null;
export const savedStepsOn = (): boolean => savedSteps === true;
function readSavedSteps(): Promise<void> {
  return savedStepsRead ??= computerApi.overview().then((overview) => { savedSteps = overview.settings.savedSteps; refreshMessageMenus(); }, () => {}).finally(() => { savedStepsRead = null; });
}
/** Keeps `savedStepsOn` current: read once, then again whenever the computer settings change. */
export function useSavedStepsSetting(): void {
  useEffect(() => { if (savedSteps === null) void readSavedSteps(); }, []);
  useCrewFeatureEvent(COMPUTER, "settings", (payload) => {
    const next = (payload as { savedSteps?: unknown } | null)?.savedSteps;
    if (typeof next === "boolean") { savedSteps = next; refreshMessageMenus(); } else void readSavedSteps();
  });
}

/** The feature's overview (settings, permissions, who has the screen), kept fresh from host events. */
export function useComputer(): { overview: ComputerOverview | null; reload: () => Promise<void>; problem: string } {
  const [overview, setOverview] = useState<ComputerOverview | null>(null);
  const [problem, setProblem] = useState("");
  const reload = useCallback(async () => {
    try { setOverview(await computerApi.overview()); setProblem(""); } catch (error) { setProblem((error as Error).message); }
  }, []);
  useEffect(() => {
    void reload();
    // Permissions change in System Settings, outside the app: check again when the window comes back.
    window.addEventListener("focus", reload);
    return () => window.removeEventListener("focus", reload);
  }, [reload]);
  useCrewFeatureEvent(COMPUTER, "control", (payload) => setOverview((current) => current && { ...current, control: payload as ComputerControlState }));
  useCrewFeatureEvent(COMPUTER, "settings", () => void reload());
  return { overview, reload, problem };
}

/** The saved pictures of one conversation, oldest first; new ones arrive as the bot takes them. */
export function useFrames(conversationId: string | null): FrameRecord[] {
  const [frames, setFrames] = useState<FrameRecord[]>([]);
  useEffect(() => {
    setFrames([]);
    if (!conversationId) return;
    let live = true;
    void computerApi.frames(conversationId).then((list) => { if (live) setFrames(list); }, () => {});
    return () => { live = false; };
  }, [conversationId]);
  useCrewFeatureEvent(COMPUTER, "frame", (payload) => {
    const record = payload as FrameRecord;
    if (record.conversationId === conversationId) setFrames((list) => list.some((entry) => entry.id === record.id) ? list : [...list, record]);
  });
  return frames;
}

const urls = new Map<string, Promise<string>>();
/** A picture as a data URL, loaded once and kept for the next viewer. */
export function frameUrl(conversationId: string, id: string): Promise<string> {
  const key = `${conversationId}/${id}`;
  let request = urls.get(key);
  if (!request) {
    request = computerApi.frame(conversationId, id);
    urls.set(key, request);
    request.catch(() => urls.delete(key));
    if (urls.size > 200) urls.delete(urls.keys().next().value!);
  }
  return request;
}
/** A frame's picture as a data URL, loaded once per frame. */
export function useFrameUrl(conversationId: string | null, id: string | null): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    setUrl(null);
    if (!conversationId || !id) return;
    let live = true;
    const request = frameUrl(conversationId, id);
    void request.then((value) => { if (live) setUrl(value); }, () => {});
    return () => { live = false; };
  }, [conversationId, id]);
  return url;
}

/** Which full-window screen view is open: the picture queue or point and ask. One at a time. */
export type ScreenOverlay =
  | { kind: "frames"; conversationId: string; frameId: string; ids?: string[] }
  | { kind: "point"; conversationId: string; chat: { kind: "bot" | "channel"; id: string }; name: string; displayId?: string | null }
  | { kind: "watch"; displayId?: string | null };
let overlay: ScreenOverlay | null = null;
const listeners = new Set<() => void>();
export const screenOverlay = {
  open(next: ScreenOverlay) { overlay = next; for (const listener of listeners) listener(); },
  close() { overlay = null; for (const listener of listeners) listener(); },
};
export function useScreenOverlay(): ScreenOverlay | null {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => overlay);
}

/** Frame ids a tool's output names ("Screenshot f-..."), in order. */
export const FRAME_ID_PATTERN = /\bf-[a-z0-9]{6,16}-[a-f0-9]{8}\b/g;
export function frameIdsIn(text: string | undefined): string[] { return text?.match(FRAME_ID_PATTERN) ?? []; }

const timeFormat = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit", second: "2-digit" });
export const clock = (at: number) => timeFormat.format(at);
