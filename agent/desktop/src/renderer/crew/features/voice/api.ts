import { useEffect, useState, useSyncExternalStore } from "react";
import { checkedBotVoice, DEFAULT_MEDIA_SETTINGS, VOICE_FEATURE, type BotVoice, type MediaCatalogView, type MediaSettings, type VoiceApi } from "../../../../crew-media.js";
import type { CrewBot } from "../../../../shared.js";
import { crewFeature, extensionOf } from "../../view.js";

export const voiceApi = crewFeature<VoiceApi>(VOICE_FEATURE);

/** Errors from the host arrive wrapped by Electron's invoke and named by their class ("MediaCallError: ..."); keep only the message. */
export const problemText = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': /, "").replace(/^(?:\w*Error:\s*)+/, "");

/** Pictures the clipboard can take: a still. An animated GIF (a generated clip as a GIF) has no Copy image. */
export const canCopyImage = (item: { kind: string; path: string }): boolean => item.kind === "image" && !/\.gif$/i.test(item.path);

/** A bot's voice settings, with defaults for anything it has not set. */
export const botVoiceOf = (bot: CrewBot | undefined): BotVoice => checkedBotVoice(extensionOf<unknown>(bot, VOICE_FEATURE));

/** A tiny store: the app-wide voice and media settings, shared by every component that reads them. */
let settings: MediaSettings = DEFAULT_MEDIA_SETTINGS;
let loaded: Promise<void> | null = null;
const listeners = new Set<() => void>();
const publish = (next: MediaSettings) => { settings = next; for (const listener of listeners) listener(); };

export function loadSettings(): Promise<void> {
  return loaded ??= voiceApi.settings().then(publish, () => { loaded = null; });
}
export function currentSettings(): MediaSettings { return settings; }
export function useMediaSettings(): MediaSettings {
  useEffect(() => { void loadSettings(); }, []);
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => settings);
}
export async function saveSettings(patch: Partial<MediaSettings>): Promise<void> {
  publish(await voiceApi.saveSettings(patch));
}

/** The gateway's voice and media models, read when a settings page opens. */
export function useMediaCatalog(): { catalog: MediaCatalogView | null; problem: string | null } {
  const [catalog, setCatalog] = useState<MediaCatalogView | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    let current = true;
    void voiceApi.catalog().then((next) => { if (current) setCatalog(next); }, (error) => { if (current) setProblem(problemText(error)); });
    return () => { current = false; };
  }, []);
  return { catalog, problem };
}

/** Bytes from the host as a playable or showable URL; revoke it when done. */
export function blobUrl(bytes: Uint8Array, mimeType: string): string {
  return URL.createObjectURL(new Blob([bytes as Uint8Array<ArrayBuffer>], { type: mimeType }));
}
