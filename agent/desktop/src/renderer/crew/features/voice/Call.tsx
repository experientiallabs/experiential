import { useEffect, useRef, useState } from "react";
import { Mic, MicOff, Phone, PhoneOff, Square } from "lucide-react";
import { clock, VOICE_OPTIONS, type CallRecord } from "../../../../crew-media.js";
import type { CrewBot, Turn } from "../../../../shared.js";
import { Button, Dialog, IconButton, StatusDot } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { botVoiceOf, useMediaCatalog, useMediaSettings, voiceApi } from "./api.js";
import { call, endNotice, talkKey, useCall, useRecordVersion, type CallFix, type CallPhase, type CallSnapshot } from "./call-store.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { useExposed } from "../../discovery/store.js";
import { Nudge } from "../../discovery/Nudge.js";
import { dictation } from "./Dictation.js";
import { talkTurn } from "./talk-turn.js";
import { Section } from "../../CrewSidebar.js";
import { useCrewFeatureEvent } from "../../view.js";
import { sameChat } from "../../shell.js";
import { closeWorkspace, useWorkspaceOpen, useWorkspacePageOpen } from "../../workspace/store.js";
import { VoicePicker } from "./VoicePicker.js";
import { useT } from "../../locales/use-locale.js";
import { useComposerMenu } from "../../composer/accessory-menu.js";
import { openProfileTab } from "../../slots/profile-tabs.js";
import { refreshTranscript } from "../../slots/refresh.js";

const PHASES: Record<CallPhase, string> = {
  connecting: "voice.call.connecting", listening: "voice.call.listening", hearing: "voice.call.listening", transcribing: "voice.call.oneMoment", working: "voice.call.working", speaking: "voice.call.speaking", approval: "voice.call.approval",
};
const isMac = () => navigator.platform.startsWith("Mac");
const holdKeys = () => isMac() ? "Control+Option" : "Ctrl+Alt";

function useTicker(active: boolean) {
  const [, setTick] = useState(0);
  useEffect(() => { if (!active) return; const timer = setInterval(() => setTick((tick) => tick + 1), 1000); return () => clearInterval(timer); }, [active]);
}

/** Three bars that follow the microphone while listening and pulse while the bot speaks. */
function Meter({ phase, level }: { phase: CallPhase; level: number }) {
  return <span className="crew-call-meter" aria-hidden="true">{[0.6, 1, 0.75].map((weight, index) => <span key={index}
    style={{ transform: `scaleY(${phase === "listening" || phase === "hearing" ? 0.2 + Math.min(1, level * weight) * 0.8 : phase === "speaking" ? 0.7 : 0.2})` }} />)}</span>;
}

/**
 * The phone in the window's header: calls the open bot. While this chat is on a call it stays the same
 * quiet button (never a pressed state: the call strip in the message box is the one place the call
 * shows) and takes you to that strip's hang-up. A channel starts its call from the chat menu.
 */
/** Starts a call with the open bot, first asking for a voice when it has none (the "Give Nova a voice" dialog). */
function useStartCall(view: CrewView): { start: () => void; setup: React.ReactNode } {
  const [setup, setSetup] = useState(false);
  const settings = useMediaSettings();
  const chat = view.selected;
  const start = () => {
    if (!chat) return;
    if (view.bot && !(botVoiceOf(view.bot).voice ?? settings.defaultVoice)) { setSetup(true); return; }
    void call.start(view, chat);
  };
  return { start, setup: setup && view.bot && chat ? <VoiceSetup bot={view.bot} close={() => setSetup(false)} startCall={() => { setSetup(false); void call.start(view, chat); }} /> : null };
}

export function CallButton({ view }: { view: CrewView }) {
  const state = useCall();
  const [button, setButton] = useState<HTMLButtonElement | null>(null);
  const t = useT();
  const { start, setup } = useStartCall(view);
  // The call button shows after a bot's first real reply (discovery), with one hint the first time.
  const shown = useExposed("first-reply");
  const chat = view.selected;
  if (!chat || !view.conversationId || !shown) return null;
  const name = view.bot?.name ?? view.channel?.name ?? "";
  // A channel starts its call from the chat menu (the header keeps faces, Threads and the panel toggle).
  if (view.channel) return null;
  if (call.on(view.conversationId)) return <IconButton label={t("voice.ui.onCall")} icon={<Phone size={15} />}
    onClick={() => document.querySelector<HTMLElement>(".crew-call-hangup")?.focus()} />;
  return <>
    <IconButton ref={setButton} label={t("voice.call.call", { name })} icon={<Phone size={15} />} disabled={!!state} onClick={start} />
    <Nudge id="call" target={button} when={!!view.bot && view.turns.length > 0} text={t("discovery.nudgeCall", { name })}
      avoid={() => [...document.querySelectorAll("#workspace-panel:not([hidden])")]} />
    {setup}
  </>;
}

/** "Call <bot>" in the message box's "+" menu, beside dictation (a channel calls from its chat menu). */
export function ComposerCall({ view }: { view: CrewView }) {
  const state = useCall();
  const t = useT();
  const { start, setup } = useStartCall(view);
  const bot = view.channel ? undefined : view.bot;
  useComposerMenu("voice-call", bot && view.conversationId ? [{ id: "voice-call", label: t("voice.call.call", { name: bot.name }), icon: <Phone size={15} />, disabled: !!state, run: start }] : null, 55);
  return <>{setup}</>;
}

/** "Give Nova a voice": shown when a call starts for a bot with no voice. The first voice is chosen already. */
function VoiceSetup({ bot, close, startCall }: { bot: CrewBot; close: () => void; startCall: () => void }) {
  const t = useT();
  const { catalog, problem } = useMediaCatalog();
  const [voice, setVoice] = useState<string | null>(botVoiceOf(bot).voice ?? VOICE_OPTIONS[0]?.id ?? null);
  const ready = !!voice && !!catalog?.speech.length;
  useEffect(() => { if (problem) console.warn(`[voice] catalog: ${problem}`); }, [problem]);
  const start = () => { if (!voice) return; void voiceApi.saveBotVoice(bot.id, { voice }).then(startCall, (error) => console.warn(`[voice] save voice: ${String(error)}`)); };
  return <Dialog title={t("voice.call.giveVoice", { name: bot.name })} onClose={close} closeLabel={t("voice.call.closeSetup")}
    footer={<><button type="button" className="crew-voice-link me-auto" onClick={() => { close(); openProfileTab("voice"); }}>{t("voice.call.allSettings")}</button>
      <Button onClick={close}>{t("common.cancel")}</Button><Button variant="primary" disabled={!ready} onClick={start}>{t("voice.call.start")}</Button></>}>
    {!catalog && !problem ? <p className="text-sm text-muted">{t("voice.call.loadingSettings")}</p>
      : problem || !catalog?.speech.length ? <p role="alert" className="text-sm text-muted">{t("voice.settings.noModel")}</p>
        : <>
          <VoicePicker value={voice} name={bot.name} onChange={(next) => setVoice(next)} />
          {ready && <p className="text-sm text-muted" role="status">{t("voice.call.voiceReady", { name: bot.name })}</p>}
        </>}
  </Dialog>;
}

/**
 * A call in progress, as the top strip of the message box: the meter, who, what it hears or says and
 * for how long, then stop reading, mute and the one hang-up.
 */
export function CallBar({ view }: { view: CrewView }) {
  const state = useCall();
  const t = useT();
  useEffect(() => { call.update(view); }, [view]);
  useTicker(!!state);
  // One microphone at a time: a call drops a dictation still recording (dictation cannot start during a call).
  useEffect(() => { if (state) void dictation.stop(false); }, [!!state]);
  useEffect(() => {
    if (!state) return;
    const owns = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      return !!target && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(target.tagName) || !!target.closest("[role=menu], dialog"));
    };
    const down = (event: KeyboardEvent) => {
      if (event.ctrlKey && event.altKey && !event.metaKey && (event.key === "Control" || event.key === "Alt")) { call.hold(true); return; }
      if (owns(event)) return;
      if (event.key === "Escape") { event.preventDefault(); void call.hangUp(); }
      if (event.key === " " && call.get()?.phase === "speaking") { event.preventDefault(); call.interrupt(); }
    };
    const up = (event: KeyboardEvent) => { if (event.key === "Control" || event.key === "Alt") call.hold(false); };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }, [!!state]);
  useEffect(() => { if (state?.problem) console.warn(`[voice] call: ${state.problem}`); }, [state?.problem]);
  if (!state || state.conversationId !== view.conversationId) return null;
  // Until anything is said, the strip says where your voice goes.
  const words = state.problem ?? (state.caption || (state.fresh && (state.phase === "connecting" || state.phase === "listening") ? t("voice.call.disclosure")
    : state.phase === "listening" ? t("voice.call.saySomething") : ""));
  const phase = phaseText(state, t);
  const group = state.chat.kind === "channel";
  return <section className="crew-call-bar" aria-label={t("voice.call.with", { name: state.name })} data-phase={state.phase}
    title={t(group ? "voice.call.groupKeysHint" : "voice.call.keysHint", { keys: holdKeys() })}>
    <Meter phase={state.phase} level={state.level} />
    <strong className="crew-call-name">{state.speakerName && state.phase === "speaking" ? state.speakerName : state.name}</strong>
    {/* "Listening · 0:03": what the call is doing and for how long, one muted run beside the name. */}
    <span className="crew-call-phase"><span aria-live="polite">{phase}</span> · <span className="crew-call-time">{clock((Date.now() - state.startedAt) / 1000)}</span></span>
    <span className="crew-call-words" aria-live="polite">{words}</span>
    {state.problem && state.fix && <CallFixButton fix={state.fix} />}
    {state.phase === "speaking" && <IconButton label={t("voice.call.stopReading")} title={t("voice.call.stopReadingTitle")} icon={<Square size={12} className="fill-current" />} onClick={() => call.interrupt()} />}
    <IconButton label={state.muted ? t("voice.call.unmute") : t("voice.call.mute")} pressed={state.muted} icon={state.muted ? <MicOff size={15} /> : <Mic size={15} />} onClick={() => call.setMuted(!state.muted)} />
    <IconButton className="crew-call-hangup" tone="danger" label={t("voice.call.hangUpOn", { name: state.name })} title={t("voice.call.hangUpTitle")} icon={<PhoneOff size={15} />} onClick={() => void call.hangUp()} />
  </section>;
}

/** What the call is doing, in a few words: checking, bringing a group in, who is working, muted or held. */
function phaseText(state: CallSnapshot, t: ReturnType<typeof useT>): string {
  if (state.muted) return t("voice.call.muted");
  if (state.holding) return t("voice.call.release", { keys: holdKeys() });
  if (state.checking) return t("voice.call.checking");
  const group = state.chat.kind === "channel";
  if (group && state.phase === "connecting") return t("voice.call.bringingIn");
  if (group && state.phase === "working" && state.speakerName) return t("voice.call.memberWorking", { name: state.speakerName });
  return t(PHASES[state.phase]);
}

/** A chat's call records, reread when a call ends. */
function useCalls(conversationId: string | null): CallRecord[] {
  const version = useRecordVersion();
  const [records, setRecords] = useState<CallRecord[]>([]);
  useEffect(() => {
    if (!conversationId) { setRecords([]); return; }
    let current = true;
    void voiceApi.calls(conversationId).then((next) => { if (current) setRecords(next); }, () => {});
    return () => { current = false; };
  }, [conversationId, version]);
  return records;
}

/** Under the last reply of a call: one row for the call, which opens its record. */
export function CallRecordRow({ turn, view }: { turn: Turn; view: CrewView }) {
  const records = useCalls(view.conversationId);
  const record = records.find((entry) => entry.runIds.at(-1) === turn.id);
  return record ? <CallRecordButton record={record} /> : null;
}

/** One call: who, how long and, when it ended by itself, why; opens its record. */
function CallRecordButton({ record }: { record: CallRecord }) {
  const [open, setOpen] = useState(false);
  const t = useT();
  const length = clock((record.endedAt - record.startedAt) / 1000);
  const ended = endNotice(record);
  return <>
    <button type="button" className="crew-call-row" aria-label={[t("voice.call.withLength", { name: record.chatName, length }), ended].filter(Boolean).join(". ")} onClick={() => setOpen(true)}>
      <Phone size={13} aria-hidden="true" /><span>{t("voice.call.with", { name: record.chatName })}</span><span className="text-muted tabular-nums">{length}</span>
      {ended && <span className="text-muted">{ended}</span>}
    </button>
    {open && <CallSheet record={record} close={() => setOpen(false)} />}
  </>;
}

/**
 * Calls that ended by themselves before anything was said (silence, the microphone stopped) have no
 * reply to sit under: they are rows of the transcript at the time they ended.
 */
const quietCalls = new Map<string, CallRecord[]>();
const loadingCalls = new Set<string>();
export function quietCallRows(view: CrewView): { key: string; at: number; node: React.ReactNode }[] {
  const id = view.conversationId;
  if (!id) return [];
  const known = quietCalls.get(id);
  if (!known && !loadingCalls.has(id)) {
    loadingCalls.add(id);
    void voiceApi.calls(id).then((records) => { quietCalls.set(id, records.filter((record) => record.runIds.length === 0)); refreshTranscript(); }, () => {})
      .finally(() => loadingCalls.delete(id));
  }
  return (known ?? []).map((record) => ({ key: `call-${record.id}`, at: record.endedAt, node: <div className="crew-message-footer"><CallRecordButton record={record} /></div> }));
}
/** A call ended: its chat's quiet calls are read again. */
export function forgetQuietCalls(conversationId: string) { quietCalls.delete(conversationId); refreshTranscript(); }

/** A call's record: who and when, what was asked, and the approvals given by voice. */
function CallSheet({ record, close }: { record: CallRecord; close: () => void }) {
  const t = useT();
  const started = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(record.startedAt);
  return <Dialog title={t("voice.call.with", { name: record.chatName })} onClose={close} closeLabel={t("voice.common.close")}>
    <p className="crew-sheet-meta">{t("voice.ui.callFacts", { started, length: clock((record.endedAt - record.startedAt) / 1000) })}{endNotice(record) ? ` · ${endNotice(record)}` : ""}</p>
    <p className="text-sm text-muted">{t("voice.call.kept", { name: record.chatName })}</p>
    {record.requests.length === 0 ? <p className="text-sm text-muted">{t("voice.call.nothingAsked")}</p>
      : <section><h3 className="crew-sheet-heading">{t("voice.call.asked")}</h3><ul className="crew-sheet-list">{record.requests.map((request, index) => <li key={index}>{request}</li>)}</ul></section>}
    {record.approvals.length > 0 && <section><h3 className="crew-sheet-heading">{t("voice.call.approvals")}</h3><ul className="crew-sheet-list">{record.approvals.map((entry, index) =>
      <li key={index}>{entry.outcome === "allowed" ? t("voice.call.allowed", { tool: entry.tool }) : t("voice.call.denied", { tool: entry.tool })}</li>)}</ul></section>}
  </Dialog>;
}

/**
 * The sidebar while a call is on and its chat is out of sight (a Workspace page over it): one plain row
 * (dot, who, what and how long) back to it. While its chat shows, the message box's call strip is the one
 * place the call shows. (Opening another chat hangs up, `call.update`.)
 */
export function CallPresence({ view }: { view: CrewView }) {
  const state = useCall();
  const t = useT();
  // Both hooks run on every render (never short-circuited).
  const workspace = useWorkspaceOpen(), page = useWorkspacePageOpen();
  const covered = workspace || page;
  const away = !!state && (covered || !sameChat(view.selected, state.chat));
  useTicker(away);
  if (!state || !away) return null;
  const phase = state.muted ? t("voice.call.muted") : t(PHASES[state.phase]);
  return <Section title={t("voice.call.onCall")}>
    <button type="button" className="crew-row crew-call-presence" aria-label={t("voice.call.backTo", { name: state.name })} onClick={() => { closeWorkspace(); view.select(state.chat); }}>
      <StatusDot status={state.phase === "approval" ? "waiting" : "on"} />
      <span className="crew-row-copy"><strong>{state.name}</strong><span>{phase} · {clock((Date.now() - state.startedAt) / 1000)}</span></span>
    </button>
  </Section>;
}

/** Listens for the global talk key the native helper reports, and for a click on the talk panel (open its chat). */
export function TalkKey({ view }: { view: CrewView }) {
  const latest = useRef(view);
  latest.current = view;
  useCrewFeatureEvent("voice", "talk-key", (payload) => {
    const state = (payload as { state?: unknown }).state;
    if (state === "down" || state === "up") talkKey(state, { down: () => void talkTurn.down(latest.current), up: () => void talkTurn.up(latest.current) });
  });
  useCrewFeatureEvent("voice", "talk-open", () => { if (talkTurn.chat) { closeWorkspace(); latest.current.select(talkTurn.chat); } });
  return null;
}

/** The one fix beside a call's problem (sign in, voice settings, the system microphone setting, try again). */
function CallFixButton({ fix }: { fix: CallFix }) {
  const t = useT();
  switch (fix) {
    case "sign-in": return <Button size="sm" onClick={() => { void call.hangUp(); void window.desktop.login().catch(() => {}); }}>{t("voice.call.signIn")}</Button>;
    case "voice-settings": return <Button size="sm" onClick={() => { void call.hangUp(); openSettings("crew-voice"); }}>{t("voice.call.voiceSettings")}</Button>;
    case "mic-settings": return <Button size="sm" onClick={() => void voiceApi.openMicrophoneSettings().catch(() => {})}>{t("voice.call.openSystemSettings")}</Button>;
    case "retry-mic": return <Button size="sm" onClick={() => void call.retryMicrophone()}>{t("voice.call.retryMic")}</Button>;
    case "call-again": return <Button size="sm" onClick={() => void call.retryMicrophone()}>{t("voice.call.callAgain")}</Button>;
  }
}
