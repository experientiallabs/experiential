import { useSyncExternalStore } from "react";
import { toolRequestAction } from "../../../../connector-writes.js";
import { hangUpPhrase, spokenDecision, type CallEnd, type CallRecord } from "../../../../crew-media.js";
import { crewAgentName, type CrewBot, type CrewChat, type DesktopEvent, type RunEvent, type ToolApproval } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { botVoiceOf, currentSettings, loadSettings, problemText, voiceApi } from "./api.js";
import { microphoneProblem, Recorder } from "./recorder.js";
import { mark } from "./probe.js";
import { speaker } from "./speaker.js";
import { t } from "../../locales/use-locale.js";
import { requestChat } from "../../chat/commands-bus.js";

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
  /** The call checks what it needs (sign-in, voice models) before the microphone opens. */
  checking?: boolean;
  /** Nothing has been said on the call yet: the strip says where your voice goes. */
  fresh?: boolean;
}

/** Seconds between spoken progress notes while a bot works. */
const NARRATE_EVERY_MS = 12_000;
/** The longest single spoken turn. */
const TURN_SECONDS = 60;
/** Tools that wait for something only the person may enter (a login, a key, a connection): a call never reads or takes them aloud. */
const CREDENTIAL_TOOLS = new Set(["request_login", "request_secret", "request_credential", "request_connector", "request_sign_in", "browser_request_sign_in"]);
/** "Everyone, ..." (or "everybody") at the start of a spoken turn in a channel call. */
const EVERYONE = /^(every(one|body)|all of you)\b[,:]?\s*/i;
/** How often the call checks for silence (idle hang-up). */
const IDLE_CHECK_MS = 1000;
/** Spoken words compared without case, accents or punctuation. */
const plain = (text: string) => text.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();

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
  /** When anyone last said anything (you, or the bot speaking or working), for the idle hang-up. */
  private lastActivity = 0;
  private idleTimer: ReturnType<typeof setInterval> | null = null;
  /** The choices of a question the bot just asked aloud: the next spoken turn that names one answers it. */
  private pendingOptions: string[] | null = null;
  /** Runs whose credential request was already said aloud. */
  private credentialSaid = new Set<string>();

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
    const chat = this.state.chat;
    const exists = chat.kind === "bot" ? view.roster.bots.some((bot) => bot.id === chat.id) : view.roster.channels.some((entry) => entry.id === chat.id);
    if (!exists) { void this.hangUp("chat-deleted"); return; }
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
    Object.assign(this, { runs: [], requests: [], approvals: [], pendingApproval: null, pendingOptions: null, lastNarration: 0, lastActivity: Date.now() });
    this.runEvents.clear(); this.spokenRuns.clear(); this.asked.clear(); this.speakerOf.clear(); this.credentialSaid.clear();
    // A channel call talks in the open thread, so the call follows the thread shown.
    const conversationId = chat.kind === "channel" && chat.thread ? chat.thread : record.conversationId;
    this.state = { chat, conversationId, name: record.name, phase: "connecting", muted: false, holding: false, caption: "", startedAt: Date.now(), level: 0, problem: null, speakerName: null, checking: true, fresh: true };
    this.patch({});
    // What a call needs, checked before the microphone opens: a call that cannot start says why, with its fix.
    const blocked = await callBlocker(view, record.name);
    if (this.state?.conversationId !== conversationId) return;
    if (blocked) { this.patch({ ...blocked, checking: false }); return; }
    this.patch({ checking: false });
    const recorder = new Recorder({
      level: (level) => { if (this.state && Math.abs(level - this.state.level) > 0.04) this.patch({ level }); },
      speech: () => { this.lastActivity = Date.now(); if (this.state?.phase === "listening") this.patch({ phase: "hearing" }); },
      lost: () => { void this.hangUp("mic-lost"); },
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
    this.watchIdle();
    // A channel call starts by saying how to direct a turn.
    if (chat.kind === "channel") {
      const channel = view.roster.channels.find((entry) => entry.id === chat.id);
      const members = view.roster.bots.filter((bot) => channel && [channel.leadId, ...channel.memberIds].includes(bot.id));
      await this.say(t("voice.call.groupPrompt", { names: members.map((bot) => bot.name).join(", ") }), this.botFor(), true);
    }
    this.listen();
  }

  /** Hangs up after the minutes of silence set in Settings > Voice and media (none while the bot works, speaks or waits for an answer). */
  private watchIdle() {
    if (this.idleTimer) clearInterval(this.idleTimer);
    this.idleTimer = setInterval(() => {
      const state = this.state, minutes = currentSettings().callIdleMinutes;
      if (!state || !minutes) return;
      if (state.phase !== "listening" && state.phase !== "connecting") { this.lastActivity = Date.now(); return; }
      if (state.holding || speaker.speaking()) { this.lastActivity = Date.now(); return; }
      if (Date.now() - this.lastActivity >= minutes * 60_000) void this.hangUp("idle");
    }, IDLE_CHECK_MS);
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
    this.lastActivity = Date.now();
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
    this.patch({ caption: text, problem: null, fix: undefined, fresh: false });
    if (hangUpPhrase(text)) { await this.hangUp(); return; }
    if (this.pendingApproval) { await this.answerApproval(text); return; }
    // A question the bot asked with choices: naming one answers with that choice, as a click on the card would.
    const options = this.pendingOptions;
    this.pendingOptions = null;
    const said = plain(text);
    const chosen = options?.find((option) => plain(option) === said) ?? options?.find((option) => plain(option) && ` ${said} `.includes(` ${plain(option)} `));
    await this.send(chosen ?? text);
  }

  private async send(text: string): Promise<void> {
    const state = this.state, view = this.view;
    if (!state || !view) return;
    // In a channel, "Atlas, ..." directs the turn to that member and "everyone, ..." to every member.
    let message = text;
    let working: string | null = null;
    if (state.chat.kind === "channel") {
      const channel = view.roster.channels.find((entry) => entry.id === state.chat.id);
      const members = view.roster.bots.filter((bot) => channel && [channel.leadId, ...channel.memberIds].includes(bot.id));
      const named = members.find((bot) => new RegExp(`^${bot.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b[,:]?`, "i").test(text.trim()));
      if (EVERYONE.test(text.trim())) message = `${members.map((bot) => `@${crewAgentName(bot)}`).join(" ")} ${text.trim().replace(EVERYONE, "")}`;
      else if (named) message = `@${crewAgentName(named)} ${text}`;
      working = (named ?? members.find((bot) => bot.id === channel?.leadId))?.name ?? null;
    }
    this.requests.push(text);
    this.lastActivity = Date.now();
    this.patch({ phase: "working", speakerName: working });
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
    if (!state || event.type !== "events" || event.conversationId !== state.conversationId) return;
    // A message typed during the call: its reply is read too, unless Settings > Voice and media says only spoken turns.
    if (!this.runs.includes(event.runId)) {
      if (!currentSettings().readTypedOnCall || !event.events.some((entry) => entry.type === "run_start")) return;
      this.runs.push(event.runId);
      if (state.phase === "listening" || state.phase === "hearing") this.patch({ phase: "working" });
    }
    this.lastActivity = Date.now();
    const store = this.runEvents.get(event.runId) ?? new Map<number, RunEvent>();
    this.runEvents.set(event.runId, store);
    for (const entry of event.events) {
      if (store.has(entry.seq)) continue;
      store.set(entry.seq, entry);
      if (entry.type === "text" && ![...store.values()].some((other) => other.type === "text" && other.seq < entry.seq)) mark("reply-started", event.runId);
      if (entry.type === "tool_start" && CREDENTIAL_TOOLS.has(entry.name) && !this.credentialSaid.has(event.runId)) {
        // A login, key or connection is entered on the chat's card, never by voice.
        this.credentialSaid.add(event.runId);
        const bot = this.botFor(event.runId);
        if (speaker.speaking()) speaker.stop();
        void this.say(t("voice.call.credential", { name: bot?.name ?? state.name }), bot, true).then(() => { if (this.state?.phase === "speaking") this.patch({ phase: "working" }); });
        continue;
      }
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
    this.pendingOptions = question && question.type === "question" && question.options.length ? [...question.options] : null;
    if (speaker.speaking()) speaker.stop();
    await this.say(spoken, this.botFor(runId));
    this.lastActivity = Date.now();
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

  /** Ends the call; `reason` says why when you did not (silence, the microphone, the chat deleted), in a notice and on its record. */
  async hangUp(reason: CallEnd = "you"): Promise<void> {
    const state = this.state;
    if (!state) return;
    this.generation += 1;
    this.state = null;
    if (this.idleTimer) { clearInterval(this.idleTimer); this.idleTimer = null; }
    for (const listener of this.listeners) listener();
    speaker.stop();
    this.recorder?.stop();
    this.recorder = null;
    this.stopEvents?.();
    this.stopEvents = null;
    const record: CallRecord = { id: "", conversationId: state.conversationId, chatName: state.name, startedAt: state.startedAt, endedAt: Date.now(),
      runIds: [...this.runs], requests: [...this.requests], approvals: [...this.approvals], ...(reason !== "you" ? { ended: reason } : {}),
      ...(reason === "idle" ? { idleMinutes: currentSettings().callIdleMinutes } : {}) };
    const notice = endNotice(record);
    if (notice) requestChat({ type: "toast", text: notice, key: "voice-call-ended" });
    else if (reason === "chat-deleted") requestChat({ type: "toast", text: t("voice.call.endedDeleted"), key: "voice-call-ended" });
    if (reason !== "chat-deleted") try { await voiceApi.recordCall(record); } catch { /* The record is a convenience; the messages are in the chat. */ }
    recordsChanged(state.conversationId);
  }
}

export const call = new Call();

/** The line a call that ended by itself leaves: after minutes of silence, or when the microphone stopped. Null when you hung up. */
export function endNotice(record: Pick<CallRecord, "ended" | "idleMinutes">): string | null {
  if (record.ended === "idle") return t("voice.call.endedIdle", { count: record.idleMinutes ?? currentSettings().callIdleMinutes });
  if (record.ended === "mic-lost") return t("voice.call.endedMic");
  return null;
}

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
const recordChangeHooks = new Set<(conversationId: string) => void>();
/** Runs `hook` with the chat whose call records changed (the transcript's quiet-call rows). */
export function onRecordsChanged(hook: (conversationId: string) => void): void { recordChangeHooks.add(hook); }
function recordsChanged(conversationId?: string) {
  recordVersion += 1;
  for (const listener of recordListeners) listener();
  if (conversationId) for (const hook of recordChangeHooks) hook(conversationId);
}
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
