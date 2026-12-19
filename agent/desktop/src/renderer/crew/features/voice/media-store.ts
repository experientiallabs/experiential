import { useEffect, useState, useSyncExternalStore } from "react";
import type { RunEvent, Turn } from "../../../../shared.js";
import { blobUrl, problemText, voiceApi } from "./api.js";

/** One file a media tool made (the runner's ToolMedia), as a card or the viewer shows it. */
export interface MediaItem {
  kind: "image" | "audio" | "video" | "transcript";
  path: string;
  mimeType: string;
  bytes: number;
  model: string;
  size?: string;
  seconds?: number;
  voice?: string;
  text?: string;
  costUsd?: number;
  costEstimated?: boolean;
  working?: boolean;
  frames?: number;
  /** What the person or bot asked for (the tool's prompt): the viewer's title. Not stored by the runner. */
  prompt?: string;
}

/** The media a tool call produced, from its `tool_end`. */
export function mediaOf(turn: Turn, toolId: string): MediaItem[] {
  const end = turn.events.find((event): event is Extract<RunEvent, { type: "tool_end" }> => event.type === "tool_end" && event.id === toolId);
  return (end?.media ?? []) as MediaItem[];
}

/** A clip's rendering progress, from its latest `tool_update`. */
export function progressOf(turn: Turn, toolId: string): { status: string; percent: number } | null {
  const update = turn.events.findLast((event) => event.type === "tool_update" && event.id === toolId) as { progress?: { status: string; percent: number } } | undefined;
  return update?.progress ?? null;
}

/** Every picture and clip of a chat, in reading order: the viewer steps through them. */
export function chatMedia(turns: readonly Turn[]): MediaItem[] {
  return turns.flatMap((turn) => {
    const shown = new Map(turn.events.flatMap((event) => event.type === "tool_start" && event.name === "attach_file" && typeof event.args.path === "string" ? [[event.id, event.args.path.replace(/^\.\//, "")]] : []));
    const prompts = new Map(turn.events.flatMap((event) => event.type === "tool_start" && typeof event.args.prompt === "string" ? [[event.id, event.args.prompt]] : []));
    return turn.events.flatMap((event): MediaItem[] => {
      if (event.type !== "tool_end" || event.isError) return [];
      const path = shown.get(event.id);
      if (path) return /\.(png|jpe?g|gif|webp)$/i.test(path) ? [{ kind: "image", path, mimeType: "", bytes: 0, model: "" }] : /\.(mp4|webm)$/i.test(path) ? [{ kind: "video", path, mimeType: "", bytes: 0, model: "" }] : [];
      const prompt = prompts.get(event.id);
      return ((event.media ?? []) as MediaItem[]).map((item) => prompt ? { ...item, prompt } : item);
    });
  }).filter((item) => item.kind === "image" || item.kind === "video");
}

/** Files read from a chat's folder, as object URLs, kept for the session (bounded). */
const cache = new Map<string, Promise<{ url: string; mimeType: string }>>();
const CACHE_LIMIT = 60;
export function mediaUrl(conversationId: string, path: string): Promise<{ url: string; mimeType: string }> {
  const key = `${conversationId}\n${path}`;
  let entry = cache.get(key);
  if (!entry) {
    entry = voiceApi.readMedia(conversationId, path).then(({ bytes, mimeType }) => ({ url: blobUrl(bytes, mimeType), mimeType }));
    entry.catch(() => cache.delete(key));
    cache.set(key, entry);
    if (cache.size > CACHE_LIMIT) {
      const [oldest, job] = cache.entries().next().value!;
      cache.delete(oldest);
      void job.then(({ url }) => URL.revokeObjectURL(url), () => {});
    }
  }
  return entry;
}

export function useMediaUrl(conversationId: string | null, path: string, retry = 0): { url: string | null; problem: string | null } {
  const [state, setState] = useState<{ url: string | null; problem: string | null }>({ url: null, problem: null });
  useEffect(() => {
    if (!conversationId) return;
    let current = true;
    setState({ url: null, problem: null });
    void mediaUrl(conversationId, path).then(({ url }) => { if (current) setState({ url, problem: null }); }, (error) => { if (current) setState({ url: null, problem: problemText(error) }); });
    return () => { current = false; };
  }, [conversationId, path, retry]);
  return state;
}

/** The viewer: open over the chat with a list of pictures and clips and the one shown. */
export interface ViewerState { conversationId: string; items: MediaItem[]; index: number }
let viewer: ViewerState | null = null;
const listeners = new Set<() => void>();
const publish = (next: ViewerState | null) => { viewer = next; for (const listener of listeners) listener(); };
export function openViewer(conversationId: string, items: MediaItem[], path: string): void {
  const index = Math.max(0, items.findIndex((item) => item.path === path));
  publish({ conversationId, items: items.length ? items : [], index });
}
export function closeViewer(): void { publish(null); }
export function stepViewer(delta: number): void {
  if (viewer && viewer.items.length > 1) publish({ ...viewer, index: (viewer.index + delta + viewer.items.length) % viewer.items.length });
}
export function useViewer(): ViewerState | null {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => viewer);
}
