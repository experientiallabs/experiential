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
  bind(view: CrewView) {
    this.insert = view.insert;
    this.report = (problem, remedy) => requestChat({ type: "toast", text: problem, key: "voice-dictation",
      ...(remedy ? { action: { label: t("voice.dictation.openSettings"), run: () => openSettings("crew-voice") } } : {}) });
  }

  async start(): Promise<void> {
    if (this.state !== "idle" || callActive()) return;
    const session = ++this.session;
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
      if (session === this.session) { this.set("idle"); this.report?.(await microphoneProblem(error)); }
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
    try {
      const { text } = await voiceApi.transcribe(audio, "audio/wav");
      mark("dictation-text", text);
      if (session === this.session && text) this.insert?.(text);
    } catch (error) {
      // The toast carries the Open Voice settings button, so the server's own pointer to Settings is dropped.
      if (session === this.session) this.report?.(t("voice.dictation.stopped", { problem: problemText(error).replace(/\s*Check Settings > Voice\.$/, "") }), "voice-settings");
    } finally {
      if (session === this.session) this.set("idle");
    }
  }

  toggle() { void (this.state === "idle" ? this.start() : this.stop()); }
}

export const dictation = new Dictation();

/** Dictation: "Start dictation" in the "+" menu (and ⌘D); while it records or transcribes, the stop control shows in the box. */
export function DictationButton({ view }: { view: CrewView }) {
  useSyncExternalStore(dictation.subscribe, dictation.snapshot);
  const t = useT();
  dictation.bind(view);
  useEffect(() => {
    const keys = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && !event.shiftKey && !event.altKey && event.key.toLowerCase() === "d") { event.preventDefault(); dictation.toggle(); }
      else if (event.key === "Escape" && dictation.state === "recording") { event.preventDefault(); void dictation.stop(); }
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  }, []);
  // Leaving the chat drops an unfinished recording.
  useEffect(() => () => { void dictation.stop(false); }, [view.conversationId]);
  const state = dictation.state;
  const recording = state === "recording";
  const busy = state === "transcribing" || state === "starting";
  const shortcut = navigator.platform.startsWith("Mac") ? "⌘D" : "Ctrl+D";
  const inMenu = useComposerMenu("voice-dictation", [{ id: "voice-dictation", label: t("voice.dictation.start"), icon: <Mic size={15} />, shortcut, disabled: state !== "idle", run: () => dictation.toggle() }], 50);
  // In a composer, the "+" menu starts dictation; the control shows only while it records or transcribes.
  if (inMenu && state === "idle") return null;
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
