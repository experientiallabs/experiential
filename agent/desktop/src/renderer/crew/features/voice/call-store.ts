import { useSyncExternalStore } from "react";
import { toolRequestAction } from "../../../../connector-writes.js";
import { hangUpPhrase, spokenDecision, type CallRecord } from "../../../../crew-media.js";
import { crewAgentName, type CrewBot, type CrewChat, type DesktopEvent, type RunEvent, type ToolApproval } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { botVoiceOf, currentSettings, loadSettings, problemText, voiceApi } from "./api.js";
import { microphoneProblem, Recorder } from "./recorder.js";
import { mark } from "./probe.js";
import { speaker } from "./speaker.js";
import { t } from "../../locales/use-locale.js";

/** What the call bar offers beside a problem: sign in, the voice settings, the system microphone setting, try the microphone again, call again. */
export type CallFix = "sign-in" | "voice-settings" | "mic-settings" | "retry-mic" | "call-again";

export type CallPhase = "connecting" | "listening" | "hearing" | "transcribing" | "working" | "speaking" | "approval";

export interface CallSnapshot {
  chat: CrewChat;
  conversationId: string;
  name: string;
  phase: CallPhase;
  muted: boolean;
  /** Push to talk is held. */
  holding: boolean;
  /** Words heard so far, or what the bot is saying. */
  caption: string;
  startedAt: number;
  level: number;
  /** What went wrong, in one line that names the step; never a generic "something went wrong". */
  problem: string | null;
  /** The problem is that the microphone did not start (the bar offers to try it again). */
  micFailed?: boolean;
  /** The one way to fix the problem the bar offers beside it. */
  fix?: CallFix;
  /** Who is speaking or working in a channel call. */
  speakerName: string | null;
}

/** Seconds between spoken progress notes while a bot works. */
const NARRATE_EVERY_MS = 12_000;
/** The longest single spoken turn. */
const TURN_SECONDS = 60;

const NARRATION: Record<string, string> = {
  bash: "running a command", read: "reading a file", write: "writing a file", edit: "editing a file", grep: "searching the files", find: "looking for files",
  ls: "looking through the folder", web_search: "searching the web", web_fetch: "reading a web page", subagent: "handing part of this to a teammate",
  generate_image: "making an image", edit_image: "changing an image", generate_video: "making a clip", send_voice_note: "recording a voice note",
};

/**
 * A take-turns voice call with one bot or a channel: you talk, a pause ends your turn, the words
 * go to the chat as your message, and the reply is read in the bot's own voice. The microphone is
 * off while the bot speaks (no echo cancellation), approvals are asked and answered aloud, and
 * leaving the chat hangs up. One call at a time.
 */
class Call {
  private state: CallSnapshot | null = null;
  private listeners = new Set<() => void>();
  private recorder: Recorder | null = null;
  private view: CrewView | null = null;
  private stopEvents: (() => void) | null = null;
  private runs: string[] = [];
  private runEvents = new Map<string, Map<number, RunEvent>>();
  private spokenRuns = new Set<string>();
  private asked = new Set<string>();
  private pendingApproval: ToolApproval | null = null;
  private requests: string[] = [];
  private approvals: CallRecord["approvals"] = [];
  private lastNarration = 0;
  private generation = 0;

  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => this.listeners.delete(listener); };
  get = () => this.state;
  private patch(next: Partial<CallSnapshot>) {
    if (!this.state) return;
    this.state = { ...this.state, ...next };
    for (const listener of this.listeners) listener();
  }
  active(): boolean { return this.state !== null; }
  on(conversationId: string | null): boolean { return !!conversationId && this.state?.conversationId === conversationId; }

  /** The latest view: approvals waiting, and whether the chat is still open. */
  update(view: CrewView) {
    this.view = view;
    if (!this.state) return;
    if (view.conversationId !== this.state.conversationId) { void this.hangUp(); return; }
    const review = view.reviews.find((entry) => entry.conversationId === this.state!.conversationId && !this.asked.has(entry.id));
    if (review) { this.asked.add(review.id); void this.askApproval(review); }
  }

  private botFor(runId?: string): CrewBot | undefined {
    const view = this.view, state = this.state;
    if (!view || !state) return undefined;
    if (state.chat.kind === "bot") return view.roster.bots.find((bot) => bot.id === state.chat.id);
    const channel = view.roster.channels.find((entry) => entry.id === state.chat.id);
    return runId ? this.speakerOf.get(runId) ?? view.roster.bots.find((bot) => bot.id === channel?.leadId) : view.roster.bots.find((bot) => bot.id === channel?.leadId);
  }
  private speakerOf = new Map<string, CrewBot>();

  async start(view: CrewView, chat: CrewChat): Promise<void> {
    if (this.state) await this.hangUp();
    await loadSettings();
    const record = chat.kind === "bot" ? view.roster.bots.find((bot) => bot.id === chat.id) : view.roster.channels.find((entry) => entry.id === chat.id);
    if (!record) return;
    const settings = currentSettings();
    if (chat.kind === "channel") {
      const channel = view.roster.channels.find((entry) => entry.id === chat.id)!;
      const silent = view.roster.bots.filter((bot) => [channel.leadId, ...channel.memberIds].includes(bot.id) && !(botVoiceOf(bot).voice ?? settings.defaultVoice));
      if (silent.length) { view.report(t("voice.call.silentMembers")); return; }
    }
    this.view = view;
    this.generation += 1;
    Object.assign(this, { runs: [], requests: [], approvals: [], pendingApproval: null, lastNarration: 0 });
    this.runEvents.clear(); this.spokenRuns.clear(); this.asked.clear(); this.speakerOf.clear();
    // A channel call talks in the open thread, so the call follows the thread shown.
    const conversationId = chat.kind === "channel" && chat.thread ? chat.thread : record.conversationId;
    this.state = { chat, conversationId, name: record.name, phase: "connecting", muted: false, holding: false, caption: "", startedAt: Date.now(), level: 0, problem: null, speakerName: null };
    this.patch({});
    // What a call needs, checked before the microphone opens: a call that cannot start says why, with its fix.
    const blocked = await callBlocker(view, record.name);
    if (blocked) { if (this.state?.conversationId === conversationId) this.patch(blocked); return; }
    const recorder = new Recorder({
      level: (level) => { if (this.state && Math.abs(level - this.state.level) > 0.04) this.patch({ level }); },
      speech: () => { if (this.state?.phase === "listening") this.patch({ phase: "hearing" }); },
      silence: () => { if (this.state && !this.state.holding && (this.state.phase === "hearing" || this.state.phase === "listening" || this.state.phase === "approval")) void this.endTurn(); },
    });
    recorder.pause = settings.turnPause;
    recorder.maxSeconds = TURN_SECONDS;
    this.recorder = recorder;
    try { await recorder.start(); }
    catch (error) {
      recorder.stop();
      this.recorder = null;
      const name = (error as Error).name;
      const fix: CallFix | undefined = name === "NotFoundError" ? undefined : name === "NotAllowedError" || name === "SecurityError" ? "mic-settings" : "retry-mic";
      this.patch({ problem: await microphoneProblem(error), micFailed: true, phase: "listening", muted: true, ...(fix ? { fix } : {}) });
      return;
    }
    this.stopEvents = window.desktop.onEvent((event) => this.event(event));
    this.listen();
  }

  /** Tries the microphone again after it failed to start. */
  async retryMicrophone(): Promise<void> {
    const state = this.state, view = this.view;
    if (state && view) await this.start(view, state.chat);
  }

  private listen() {
    if (!this.state) return;
    this.recorder?.reset();
    this.recorder?.setMuted(this.state.muted);
    this.patch({ phase: this.pendingApproval ? "approval" : "listening", caption: this.pendingApproval ? this.state.caption : "" });
  }

  private async say(text: string, bot: CrewBot | undefined, raw = false): Promise<void> {
    if (!this.state || !text.trim()) return;
    const generation = this.generation;
    this.recorder?.setMuted(true);
    this.patch({ phase: "speaking", caption: text.length > 200 ? `${text.slice(0, 200)}...` : text, speakerName: bot?.name ?? null });
    const settings = currentSettings();
    const own = botVoiceOf(bot);
    await speaker.speak("call", text, { ...(bot ? { botId: bot.id } : {}), rate: own.playbackRate ?? settings.playbackRate, raw });
    if (generation !== this.generation) return;
  }

  /** Space while the bot speaks: stop it and listen. */
  interrupt() {
    if (this.state?.phase !== "speaking") return;
    speaker.stop();
  }

  private async endTurn(): Promise<void> {
    const recorder = this.recorder, state = this.state;
    if (!recorder || !state) return;
    const audio = recorder.heard() ? recorder.take() : null;
    if (!audio) { this.listen(); return; }
    mark("turn-ended");
    recorder.setMuted(true);
    const generation = this.generation;
    this.patch({ phase: "transcribing", holding: false });
    let text: string;
    try { text = (await voiceApi.transcribe(audio, "audio/wav")).text; }
    catch (error) {
      if (generation !== this.generation) return;
      console.warn(`[voice] transcribe: ${problemText(error)}`);
      this.patch({ problem: t("voice.call.failedHearing") });
      this.listen();
      return;
    }
    if (generation !== this.generation) return;
    mark("transcribed", text);
    if (!text.trim()) { this.listen(); return; }
    this.patch({ caption: text, problem: null, fix: undefined });
    if (hangUpPhrase(text)) { await this.hangUp(); return; }
    if (this.pendingApproval) { await this.answerApproval(text); return; }
    await this.send(text);
  }

  private async send(text: string): Promise<void> {
    const state = this.state, view = this.view;
    if (!state || !view) return;
    // In a channel, "Atlas, ..." directs the turn to that member.
    let message = text;
    if (state.chat.kind === "channel") {
      const channel = view.roster.channels.find((entry) => entry.id === state.chat.id);
      const members = view.roster.bots.filter((bot) => channel && [channel.leadId, ...channel.memberIds].includes(bot.id));
      const named = members.find((bot) => new RegExp(`^${bot.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b[,:]?`, "i").test(text.trim()));
      if (named) message = `@${crewAgentName(named)} ${text}`;
    }
    this.requests.push(text);
    this.patch({ phase: "working" });
    try {
      const conversation = await window.desktop.crew.send(state.chat, message);
      const runId = conversation.runs.at(-1);
      mark("sent", runId);
      if (runId && !this.runs.includes(runId)) this.runs.push(runId);
      await view.refresh();
    } catch (error) {
      console.warn(`[voice] send: ${problemText(error)}`);
      this.patch({ problem: t("voice.call.failedSending", { name: state.name }) });
      this.listen();
    }
  }

  private event(event: DesktopEvent) {
    const state = this.state;
    if (!state || event.type !== "events" || event.conversationId !== state.conversationId || !this.runs.includes(event.runId)) return;
    const store = this.runEvents.get(event.runId) ?? new Map<number, RunEvent>();
    this.runEvents.set(event.runId, store);
    for (const entry of event.events) {
      if (store.has(entry.seq)) continue;
      store.set(entry.seq, entry);
      if (entry.type === "text" && ![...store.values()].some((other) => other.type === "text" && other.seq < entry.seq)) mark("reply-started", event.runId);
      if (entry.type === "tool_start" && state.phase === "working" && Date.now() - this.lastNarration > NARRATE_EVERY_MS && !speaker.speaking()) {
        this.lastNarration = Date.now();
        const doing = NARRATION[entry.name];
        if (doing) void this.say(`${doing[0]!.toUpperCase()}${doing.slice(1)}.`, this.botFor(event.runId), true).then(() => { if (this.state?.phase === "speaking") this.patch({ phase: "working" }); });
      }
      if (entry.type === "run_end" && !this.spokenRuns.has(event.runId)) {
        mark("reply-ended", event.runId);
        this.spokenRuns.add(event.runId);
        void this.reply(event.runId, [...store.values()].sort((a, b) => a.seq - b.seq));
      }
    }
  }

  private async reply(runId: string, events: RunEvent[]): Promise<void> {
    const state = this.state;
    if (!state) return;
    if (state.chat.kind === "channel") {
      const map = await window.desktop.crew.speakers(state.chat.id).catch(() => ({} as Record<string, string>));
      const bot = this.view?.roster.bots.find((entry) => entry.id === map[runId]);
      if (bot) this.speakerOf.set(runId, bot);
    }
    const text = events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("");
    const question = events.findLast((event) => event.type === "question");
    const end = events.findLast((event) => event.type === "run_end");
    const spoken = [text, question && question.type === "question" ? `${question.question} ${question.options.length ? `You can say: ${question.options.join(", ")}.` : ""}` : ""]
      .filter(Boolean).join("\n\n") || (end && end.type === "run_end" && end.status !== "complete" ? "I couldn't finish that. The details are in the chat." : "");
    if (speaker.speaking()) speaker.stop();
    await this.say(spoken, this.botFor(runId));
    if (this.state) this.listen();
  }

  private async askApproval(review: ToolApproval) {
    if (!this.state) return;
    this.pendingApproval = review;
    if (speaker.speaking()) speaker.stop();
    const bot = this.botFor(this.runs.at(-1));
    const skill = review.tool.toLowerCase().includes("skill");
    await this.say(skill
      ? `${bot?.name ?? "The bot"} wants to use a skill. Open this chat to review the complete skill before approving it. You can say no now to deny it.`
      : `${bot?.name ?? "The bot"} asks to ${toolRequestAction(review).toLowerCase()}. Say yes to allow it, or no to deny it.`, bot, true);
    if (this.state) this.listen();
  }

  private async answerApproval(transcript: string) {
    const review = this.pendingApproval;
    if (!review) return;
    const decision = spokenDecision(transcript);
    const skill = review.tool.toLowerCase().includes("skill");
    if (decision === null || (decision === "yes" && skill)) {
      await this.say(skill ? "Please approve skills in the chat. Say no to deny it." : "Sorry, is that a yes or a no?", this.botFor(this.runs.at(-1)), true);
      if (this.state) this.listen();
      return;
    }
    this.pendingApproval = null;
    this.approvals.push({ tool: toolRequestAction(review), outcome: decision === "yes" ? "allowed" : "denied" });
    try { await window.desktop.decideTool(review.id, decision === "yes" ? "allow-once" : "deny"); }
    catch (error) { console.warn(`[voice] approval: ${problemText(error)}`); this.patch({ problem: t("voice.call.failedApproval") }); }
    this.patch({ phase: "working" });
  }

  setMuted(muted: boolean) { this.recorder?.setMuted(muted || this.state?.phase === "speaking"); this.patch({ muted }); }
  /** Push to talk: hold to record past pauses, release to send. */
  hold(holding: boolean) {
    const state = this.state;
    if (!state || !this.recorder || state.holding === holding) return;
    if (holding) {
      if (state.phase === "speaking") speaker.stop();
      if (state.phase !== "listening" && state.phase !== "hearing" && state.phase !== "approval" && state.phase !== "speaking") return;
      this.recorder.reset();
      this.recorder.setMuted(false);
      this.recorder.pause = 0;
      this.patch({ holding: true, phase: "hearing" });
    } else {
      this.recorder.pause = currentSettings().turnPause;
      this.patch({ holding: false });
      void this.endTurn();
    }
  }
  clearProblem() { this.patch({ problem: null, fix: undefined }); }

  async hangUp(): Promise<void> {
    const state = this.state;
    if (!state) return;
    this.generation += 1;
    this.state = null;
    for (const listener of this.listeners) listener();
    speaker.stop();
    this.recorder?.stop();
    this.recorder = null;
    this.stopEvents?.();
    this.stopEvents = null;
    const record: CallRecord = { id: "", conversationId: state.conversationId, chatName: state.name, startedAt: state.startedAt, endedAt: Date.now(),
      runIds: [...this.runs], requests: [...this.requests], approvals: [...this.approvals] };
    try { await voiceApi.recordCall(record); } catch { /* The record is a convenience; the messages are in the chat. */ }
    recordsChanged();
  }
}

export const call = new Call();

/**
 * The global talk key (a native helper reports the hold and release of a key held in any app).
 * Holding talks on the call in progress, else dictates into the open chat; releasing sends.
 * The helper is wired in the integration pass: it emits the voice feature's `talk-key` event.
 */
export function talkKey(state: "down" | "up", dictate: { start(): void; stop(): void }): void {
  if (call.active()) { call.hold(state === "down"); return; }
  if (state === "down") dictate.start(); else dictate.stop();
}
export const callActive = () => call.active();
export function useCall(): CallSnapshot | null { return useSyncExternalStore(call.subscribe, call.get, () => null); }

/** Call records changed: rows in the transcript reread them. */
const recordListeners = new Set<() => void>();
let recordVersion = 0;
function recordsChanged() { recordVersion += 1; for (const listener of recordListeners) listener(); }
export function useRecordVersion(): number {
  return useSyncExternalStore((listener) => { recordListeners.add(listener); return () => recordListeners.delete(listener); }, () => recordVersion);
}

/**
 * Why a call cannot start, before it opens the microphone: signed out, or the account has no voice
 * (speaking) or no hearing (transcription) model. Null when nothing stands in the way.
 */
export async function callBlocker(view: CrewView, name: string): Promise<Partial<CallSnapshot> | null> {
  if (!view.state.connected) return { problem: t("voice.call.signedOut", { name }), fix: "sign-in" };
  const catalog = await voiceApi.catalog().catch(() => null);
  if (!catalog || catalog.problem) return { problem: t("voice.call.cantReach"), fix: "call-again" };
  if (!catalog.speech.length) return { problem: t("voice.call.noVoice"), fix: "voice-settings" };
  if (!catalog.transcription.length) return { problem: t("voice.call.noHearing"), fix: "voice-settings" };
  return null;
}
