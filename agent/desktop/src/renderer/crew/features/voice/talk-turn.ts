import type { TalkPanelView } from "../../../../crew-media.js";
import type { CrewChat, DesktopEvent } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { t } from "../../locales/use-locale.js";
import { problemText, voiceApi } from "./api.js";
import { microphoneProblem, Recorder } from "./recorder.js";

/** How long the panel stays after an answer, or after a line that needs no answer. */
const ANSWER_LINGER_MS = 15_000;
const NOTICE_LINGER_MS = 4_000;

/**
 * Push to talk from any app: while the talk key is held the microphone records, and the panel at the
 * bottom of the screen says so; on release the words are transcribed and sent to the open chat, and
 * the panel shows the answer as it arrives. Clicking the panel opens that chat. One turn at a time.
 */
class TalkTurn {
  private recorder: Recorder | null = null;
  private session = 0;
  private stopEvents: (() => void) | null = null;
  /** The chat the last turn talked to: the panel opens it. */
  chat: CrewChat | null = null;

  private show(view: Omit<TalkPanelView, "open"> & { open?: string }, linger?: number) {
    void voiceApi.talkPanel({ open: view.open ?? t("voice.talk.open", { name: view.name }), ...view }, linger).catch(() => {});
  }

  async down(view: CrewView): Promise<void> {
    if (this.recorder) return;
    const session = ++this.session;
    this.stopEvents?.(); this.stopEvents = null;
    const chat = view.selected;
    const name = view.bot?.name ?? view.channel?.name ?? "";
    if (!chat || !view.conversationId) { this.show({ name: t("voice.tab"), phase: t("voice.talk.noChat"), live: false }, NOTICE_LINGER_MS); return; }
    this.chat = chat;
    const recorder = new Recorder();
    this.recorder = recorder;
    this.show({ name, phase: t("voice.talk.listening"), live: true });
    try { await recorder.start(); }
    catch (error) {
      recorder.stop();
      if (session === this.session) { this.recorder = null; this.show({ name, phase: await microphoneProblem(error), live: false }, NOTICE_LINGER_MS); }
    }
  }

  async up(view: CrewView): Promise<void> {
    const recorder = this.recorder, chat = this.chat;
    if (!recorder || !chat) return;
    this.recorder = null;
    const session = this.session;
    const audio = recorder.take();
    recorder.stop();
    const name = view.roster.bots.find((bot) => chat.kind === "bot" && bot.id === chat.id)?.name ?? view.roster.channels.find((entry) => chat.kind === "channel" && entry.id === chat.id)?.name ?? "";
    if (!audio) { this.show({ name, phase: t("voice.talk.nothing"), live: false }, NOTICE_LINGER_MS); return; }
    this.show({ name, phase: t("voice.call.oneMoment"), live: true });
    let text: string;
    try { text = (await voiceApi.transcribe(audio, "audio/wav")).text.trim(); }
    catch (error) { console.warn(`[voice] talk key: ${problemText(error)}`); if (session === this.session) this.show({ name, phase: t("voice.call.failedHearing"), live: false }, NOTICE_LINGER_MS); return; }
    if (session !== this.session) return;
    if (!text) { this.show({ name, phase: t("voice.talk.nothing"), live: false }, NOTICE_LINGER_MS); return; }
    const heard = t("voice.talk.heard", { text });
    this.show({ name, phase: t("voice.call.memberWorking", { name }), heard, live: true });
    try {
      const conversation = await window.desktop.crew.send(chat, text);
      const runId = conversation.runs.at(-1);
      if (!runId || session !== this.session) return;
      void view.refresh();
      this.follow(conversation.id, runId, name, heard, session);
    } catch (error) {
      console.warn(`[voice] talk key send: ${problemText(error)}`);
      this.show({ name, phase: t("voice.talk.failed"), heard, live: false }, NOTICE_LINGER_MS);
    }
  }

  /** The answer, as it streams, until the run ends. */
  private follow(conversationId: string, runId: string, name: string, heard: string, session: number) {
    let answer = "";
    const seen = new Set<number>();
    this.stopEvents = window.desktop.onEvent((event: DesktopEvent) => {
      if (event.type !== "events" || event.conversationId !== conversationId || event.runId !== runId || session !== this.session) return;
      let ended = false;
      for (const entry of event.events) {
        if (seen.has(entry.seq)) continue;
        seen.add(entry.seq);
        if (entry.type === "text") answer += entry.delta;
        if (entry.type === "run_end") ended = true;
      }
      const shown = answer.trim();
      if (ended) { this.stopEvents?.(); this.stopEvents = null; this.show({ name, phase: t("voice.talk.answered"), heard, answer: shown, live: false }, ANSWER_LINGER_MS); }
      else if (shown) this.show({ name, phase: t("voice.call.memberWorking", { name }), heard, answer: shown, live: true });
    });
  }
}

export const talkTurn = new TalkTurn();
