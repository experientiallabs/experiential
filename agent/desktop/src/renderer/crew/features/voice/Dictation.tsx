import { useEffect, useState, useSyncExternalStore } from "react";
import { clock } from "../../../../crew-media.js";
import { IconButton } from "../../../ui/index.js";
import { LoaderCircle, Mic, Square } from "lucide-react";
import type { CrewView } from "../../slots/types.js";
import { useComposerMenu } from "../../composer/accessory-menu.js";
import { problemText, voiceApi } from "./api.js";
import { callActive } from "./call-store.js";
import { mark } from "./probe.js";
import { requestChat } from "../../chat/commands-bus.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { microphoneProblem, Recorder } from "./recorder.js";
import { t, useT } from "../../locales/use-locale.js";

type DictationState = "idle" | "starting" | "recording" | "transcribing";
/** The key of dictation's one toast: a later problem replaces it, a new recording takes it back. */
const TOAST = "voice-dictation";

/**
 * Dictation into the message box: record until stopped (the button, Cmd+D or Esc), then the words
 * land in the draft. A session counter keeps a late microphone grant or transcript out of the next one.
 */
class Dictation {
  state: DictationState = "idle";
  level = 0;
  /** When the current recording started (ms), for the timer beside the stop button. */
  startedAt = 0;
  private recorder: Recorder | null = null;
  private session = 0;
  private listeners = new Set<() => void>();
  private insert: ((text: string) => void) | null = null;
  private report: ((problem: string, remedy?: "voice-settings") => void) | null = null;
  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => this.listeners.delete(listener); };
  snapshot = () => `${this.state}:${Math.round(this.level * 10)}`;
  private set(state: DictationState) { this.state = state; for (const listener of this.listeners) listener(); }

  // A dictation problem is one calm toast, never the window's error strip that pushes the chat down.
  // A failed transcription names its remedy: the speech recognition model is chosen in Voice settings.
  /** Signed in: dictation needs the gateway to transcribe. */
  private connected = true;
  bind(view: CrewView) {
    this.insert = view.insert;
    this.connected = view.state.connected;
    this.report = (problem, remedy) => requestChat({ type: "toast", text: problem, key: TOAST,
      ...(remedy ? { action: { label: t("voice.dictation.openSettings"), run: () => openSettings("crew-voice") } } : {}) });
  }

  /**
   * One state source: a failure returns the control to idle and raises its toast in the same step,
   * and a new recording takes back an earlier failure's toast, so the box never shows a running
   * timer beside "Dictation stopped".
   */
  private fail(problem: string, remedy?: "voice-settings") {
    this.recorder = null;
    this.level = 0;
    this.set("idle");
    this.report?.(problem, remedy);
  }

  async start(): Promise<void> {
    if (this.state !== "idle" || callActive() || !this.connected) return;
    const session = ++this.session;
    requestChat({ type: "dismiss-toast", key: TOAST });
    this.set("starting");
    const recorder = new Recorder({ level: (level) => { this.level = level; for (const listener of this.listeners) listener(); } });
    try {
      await recorder.start();
      if (session !== this.session) { recorder.stop(); return; }
      this.recorder = recorder;
      this.startedAt = Date.now();
      this.set("recording");
    } catch (error) {
      recorder.stop();
      if (session !== this.session) return;
      const problem = await microphoneProblem(error);
      if (session === this.session) this.fail(problem);
    }
  }

  /** Stops recording and sends the words to the message box (`keep` false drops them). */
  async stop(keep = true): Promise<void> {
    const recorder = this.recorder;
    if (!recorder) { if (this.state === "starting") { this.session += 1; this.set("idle"); } return; }
    this.recorder = null;
    const session = this.session;
    const audio = recorder.take();
    recorder.stop();
    this.level = 0;
    if (!keep || !audio) { this.set("idle"); return; }
    this.set("transcribing");
    mark("dictation-stopped");
    let text: string;
    try {
      ({ text } = await voiceApi.transcribe(audio, "audio/wav"));
    } catch (error) {
      // The toast carries the Open Voice settings button, so the server's own pointer to Settings is dropped.
      if (session === this.session) this.fail(t("voice.dictation.stopped", { problem: problemText(error).replace(/\s*Check Settings > Voice\.$/, "") }), "voice-settings");
      return;
    }
    mark("dictation-text", text);
    if (session !== this.session) return;
    this.set("idle");
    if (text) this.insert?.(text);
  }

  toggle() { void (this.state === "idle" ? this.start() : this.stop()); }
}

export const dictation = new Dictation();

/**
 * Cmd+D and Esc, listened for once however many message boxes show the control (a chat and a
 * thread beside it): two listeners would start and stop the same recording in one key press.
 */
let keyUsers = 0;
const dictationKeys = (event: KeyboardEvent) => {
  if ((event.metaKey || event.ctrlKey) && !event.shiftKey && !event.altKey && event.key.toLowerCase() === "d") { event.preventDefault(); dictation.toggle(); }
  else if (event.key === "Escape" && dictation.state === "recording") { event.preventDefault(); void dictation.stop(); }
};
function listenForKeys(): () => void {
  if (keyUsers++ === 0) window.addEventListener("keydown", dictationKeys);
  return () => { if (--keyUsers === 0) window.removeEventListener("keydown", dictationKeys); };
}

/** Dictation: "Start dictation" in the "+" menu (and ⌘D); while it records or transcribes, the stop control shows in the box. */
export function DictationButton({ view }: { view: CrewView }) {
  useSyncExternalStore(dictation.subscribe, dictation.snapshot);
  const t = useT();
  dictation.bind(view);
  useEffect(listenForKeys, []);
  // Leaving the chat drops an unfinished recording.
  useEffect(() => () => { void dictation.stop(false); }, [view.conversationId]);
  const state = dictation.state;
  const recording = state === "recording";
  const busy = state === "transcribing" || state === "starting";
  const shortcut = navigator.platform.startsWith("Mac") ? "⌘D" : "Ctrl+D";
  // Signed out, there is no gateway to transcribe: dictation is not offered.
  const connected = view.state.connected;
  const inMenu = useComposerMenu("voice-dictation", connected ? [{ id: "voice-dictation", label: t("voice.dictation.start"), icon: <Mic size={15} />, shortcut, disabled: state !== "idle", run: () => dictation.toggle() }] : null, 50);
  // In a composer, the "+" menu starts dictation; the control shows only while it records or transcribes.
  if ((inMenu || !connected) && state === "idle") return null;
  return <span className="crew-dictation" data-state={state}>
    <IconButton className="crew-mic" pressed={recording} disabled={busy} tone={recording ? "danger" : "default"}
      label={recording ? t("voice.dictation.stop") : state === "transcribing" ? t("voice.dictation.transcribing") : t("voice.dictation.start")}
      title={recording ? t("voice.dictation.stopTitle", { shortcut }) : t("voice.dictation.startTitle", { shortcut })} onClick={() => dictation.toggle()}
      icon={busy ? <LoaderCircle size={15} className="animate-spin" /> : recording ? <Square size={12} className="fill-current" /> : <Mic size={15} />} />
    {recording && <RecordingTime since={dictation.startedAt} />}
  </span>;
}

/** How long dictation has been recording, ticking each second. */
function RecordingTime({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 500); return () => clearInterval(timer); }, []);
  return <span className="crew-dictation-time" aria-hidden="true">{clock(Math.max(0, (now - since) / 1000))}</span>;
}
