import { useEffect, useRef } from "react";
import type { CrewBot, RunEvent } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { botVoiceOf, currentSettings, loadSettings } from "./api.js";
import { call } from "./call-store.js";
import { refreshFirstClip } from "./MediaCards.js";
import { speaker } from "./speaker.js";

/**
 * Speaks the replies of bots with "Read replies aloud" as they finish, even when another chat is
 * open. A bot on a call does not (the call reads its replies), and only runs that end after the
 * app started are read, never history.
 */
export function AutoRead({ view }: { view: CrewView }) {
  const latest = useRef(view);
  latest.current = view;
  useEffect(() => {
    const texts = new Map<string, { seen: Set<number>; text: string }>();
    return window.desktop.onEvent((event) => {
      if (event.type !== "events") return;
      const key = `${event.conversationId}:${event.runId}`;
      const entry = texts.get(key) ?? { seen: new Set<number>(), text: "" };
      texts.set(key, entry);
      let ended: RunEvent | undefined;
      for (const item of event.events) {
        if (entry.seen.has(item.seq)) continue;
        entry.seen.add(item.seq);
        if (item.type === "text") entry.text += item.delta;
        if (item.type === "run_end") ended = item;
      }
      if (!ended || ended.type !== "run_end") return;
      texts.delete(key);
      refreshFirstClip();
      if (ended.status !== "complete" || !entry.text.trim() || call.on(event.conversationId)) return;
      void (async () => {
        const { roster } = latest.current;
        let bot: CrewBot | undefined = roster.bots.find((entry) => entry.conversationId === event.conversationId);
        const channel = roster.channels.find((entry) => entry.conversationId === event.conversationId);
        if (channel) {
          const speakers = await window.desktop.crew.speakers(channel.id).catch(() => ({} as Record<string, string>));
          bot = roster.bots.find((entry) => entry.id === (speakers[event.runId] ?? channel.leadId));
        }
        if (!bot) return;
        const own = botVoiceOf(bot);
        if (!own.readAloud) return;
        await loadSettings();
        const settings = currentSettings();
        if (!(own.voice ?? settings.defaultVoice)) return;
        void speaker.speak(`read-${event.runId}`, entry.text, { botId: bot.id, rate: own.playbackRate ?? settings.playbackRate });
      })();
    });
  }, []);
  return null;
}
