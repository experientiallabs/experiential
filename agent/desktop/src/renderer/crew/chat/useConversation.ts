import { useCallback, useEffect, useState } from "react";
import { activePath, emptyMeta } from "../../../crew-chat-branches.js";
import type { ChatApi, ConversationMeta, ConversationQueue } from "../../../crew-chat-types.js";
import { crewFeature, useCrewFeatureEvent } from "../view.js";

export const chatApi = crewFeature<ChatApi>("chat");
/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
export const problemText = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** A conversation's branches, pins, reactions and queue, kept current from the host's events. */
export function useConversation(conversationId: string | null, runs: readonly string[]) {
  const [meta, setMeta] = useState<ConversationMeta>(emptyMeta());
  const [queue, setQueue] = useState<ConversationQueue>({ items: [], paused: false });
  const [loaded, setLoaded] = useState<string | null>(null);
  const reload = useCallback(async () => {
    if (!conversationId) return;
    const [nextMeta, nextQueue] = await Promise.all([chatApi.meta(conversationId), chatApi.queue(conversationId)]);
    setMeta(nextMeta); setQueue(nextQueue); setLoaded(conversationId);
  }, [conversationId]);
  useEffect(() => {
    setMeta(emptyMeta()); setQueue({ items: [], paused: false }); setLoaded(null);
    void reload().catch(() => {});
  }, [reload]);
  useCrewFeatureEvent("chat", "meta", (payload) => {
    if ((payload as { conversationId?: string })?.conversationId === conversationId) void chatApi.meta(conversationId!).then(setMeta, () => {});
  });
  useCrewFeatureEvent("chat", "queue", (payload) => {
    if ((payload as { conversationId?: string })?.conversationId === conversationId) void chatApi.queue(conversationId!).then(setQueue, () => {});
  });
  const path = activePath(runs, meta);
  return { meta, setMeta, queue, setQueue, path, loaded: loaded === conversationId, reload };
}
