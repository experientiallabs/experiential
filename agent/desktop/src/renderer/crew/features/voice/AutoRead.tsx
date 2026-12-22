import { useEffect, useRef } from "react";
import type { CrewBot } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { botVoiceOf, currentSettings, loadSettings } from "./api.js";
import { call } from "./call-store.js";
import { speaker, type StreamingReading } from "./speaker.js";

/** One reply being read: its text so far and its reading (null: this reply is not read aloud; undefined: not decided yet). */
interface Reply { seen: Set<number>; text: string; reading?: StreamingReading | null; deciding?: boolean; ended?: "complete" | "other" }

/**
 * Speaks the replies of bots with "Read replies aloud" while they stream, block by block, even when
 * another chat is open. A bot on a call does not (the call reads its replies), and only runs that
 * stream after the app started are read, never history.
 */
export function AutoRead({ view }: { view: CrewView }) {
  const latest = useRef(view);
  latest.current = view;
  useEffect(() => {
    const replies = new Map<string, Reply>();
    /** The bot whose reply this is, when it reads its replies aloud and has a voice. */
    const reader = async (conversationId: string, runId: string): Promise<CrewBot | null> => {
      const { roster } = latest.current;
      let bot: CrewBot | undefined = roster.bots.find((entry) => entry.conversationId === conversationId);
      const channel = roster.channels.find((entry) => entry.conversationId === conversationId);
      if (channel) {
        const speakers = await window.desktop.crew.speakers(channel.id).catch(() => ({} as Record<string, string>));
        bot = roster.bots.find((entry) => entry.id === (speakers[runId] ?? channel.leadId));
      }
      if (!bot) return null;
      const own = botVoiceOf(bot);
      if (!own.readAloud) return null;
      await loadSettings();
      return own.voice ?? currentSettings().defaultVoice ? bot : null;
    };
    const settle = (key: string, reply: Reply) => {
      if (!reply.ended || reply.reading === undefined) return;
      replies.delete(key);
      if (!reply.reading) return;
      if (reply.ended === "complete") reply.reading.end(reply.text);
      else if (speaker.get().key === key) speaker.stop();
    };
    return window.desktop.onEvent((event) => {
      if (event.type !== "events") return;
      const key = `read-${event.runId}`;
      const reply = replies.get(key) ?? { seen: new Set<number>(), text: "" };
      replies.set(key, reply);
      let grew = false;
      for (const item of event.events) {
        if (reply.seen.has(item.seq)) continue;
        reply.seen.add(item.seq);
        if (item.type === "text") { reply.text += item.delta; grew = true; }
        if (item.type === "run_end") reply.ended = item.status === "complete" ? "complete" : "other";
      }
      if (call.on(event.conversationId)) { replies.delete(key); return; }
      if (reply.reading === undefined && !reply.deciding && (grew || reply.ended)) {
        reply.deciding = true;
        void reader(event.conversationId, event.runId).then((bot) => {
          reply.deciding = false;
          if (!bot || !reply.text.trim() && reply.ended) { reply.reading = null; settle(key, reply); return; }
          const own = botVoiceOf(bot);
          reply.reading = speaker.stream(key, { botId: bot.id, rate: own.playbackRate ?? currentSettings().playbackRate });
          reply.reading.add(reply.text);
          settle(key, reply);
        }, () => { reply.deciding = false; reply.reading = null; settle(key, reply); });
        return;
      }
      if (reply.reading && grew) reply.reading.add(reply.text);
      settle(key, reply);
    });
  }, []);
  return null;
}
