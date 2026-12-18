import { useEffect, useRef, useState } from "react";
import { ChevronDown, Mic, MicOff, Phone, PhoneOff, Square, X } from "lucide-react";
import { clock, type CallRecord } from "../../../../crew-media.js";
import type { CrewBot, Turn } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { botVoiceOf, useMediaCatalog, useMediaSettings, voiceApi } from "./api.js";
import { call, talkKey, useCall, useRecordVersion, type CallPhase } from "./call-store.js";
import { dictation } from "./Dictation.js";
import { Section } from "../../CrewSidebar.js";
import { useCrewFeatureEvent } from "../../view.js";
import { VoicePicker } from "./VoicePicker.js";

const PHASES: Record<CallPhase, string> = {
  connecting: "Connecting", listening: "Listening", hearing: "Listening", transcribing: "One moment", working: "Working", speaking: "Speaking", approval: "Waiting for your answer",
};
const isMac = () => navigator.platform.startsWith("Mac");
const holdKeys = () => isMac() ? "Control+Option" : "Ctrl+Alt";

function useTicker(active: boolean) {
  const [, setTick] = useState(0);
  useEffect(() => { if (!active) return; const timer = setInterval(() => setTick((tick) => tick + 1), 1000); return () => clearInterval(timer); }, [active]);
}

/** The phone in the window's header: call the open bot or channel, with the call mode beside it. */
export function CallButton({ view }: { view: CrewView }) {
  const state = useCall();
  const [menu, setMenu] = useState(false);
  const [setup, setSetup] = useState(false);
  const settings = useMediaSettings();
  const chat = view.selected;
  if (!chat || !view.conversationId) return null;
  const name = view.bot?.name ?? view.channel?.name ?? "";
  const onThisCall = call.on(view.conversationId);
  const start = () => {
    if (view.bot && !(botVoiceOf(view.bot).voice ?? settings.defaultVoice)) { setSetup(true); return; }
    void call.start(view, chat);
  };
  return <span className="crew-call-split">
    <button type="button" className="crew-call-main" aria-label={onThisCall ? `Hang up on ${name}` : `Call ${name}`} title={onThisCall ? "Hang up (Esc)" : `Call ${name}`}
      data-active={onThisCall || undefined} disabled={!!state && !onThisCall} onClick={() => onThisCall ? void call.hangUp() : start()}>
      {onThisCall ? <PhoneOff size={15} /> : <Phone size={15} />}
    </button>
    <button type="button" className="crew-call-mode" aria-label="Call mode" aria-haspopup="menu" aria-expanded={menu} onClick={() => setMenu(!menu)}><ChevronDown size={13} /></button>
    {menu && <div role="menu" className="crew-menu crew-call-menu" onKeyDown={(event) => { if (event.key === "Escape") setMenu(false); }}>
      <button type="button" role="menuitemradio" aria-checked="true" onClick={() => { setMenu(false); start(); }}>
        <strong>Take turns</strong><span>You talk, then {name} answers in its own voice.</span>
      </button>
      <button type="button" role="menuitemradio" aria-checked="false" aria-disabled="true" disabled>
        <strong>Live</strong><span>Talk over each other. Needs a streaming speech lane the gateway does not offer yet.</span>
      </button>
    </div>}
    {setup && view.bot && <VoiceSetup bot={view.bot} close={() => setSetup(false)} startCall={() => { setSetup(false); void call.start(view, chat); }} />}
  </span>;
}

/** "Give Nova a voice": shown when a call starts for a bot with no voice. */
function VoiceSetup({ bot, close, startCall }: { bot: CrewBot; close: () => void; startCall: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { catalog, problem } = useMediaCatalog();
  const [voice, setVoice] = useState<string | null>(botVoiceOf(bot).voice);
  useEffect(() => { dialog.current?.showModal(); }, []);
  const ready = !!voice && !!catalog?.speech.length;
  return <dialog ref={dialog} className="crew-dialog" aria-label={`Give ${bot.name} a voice`} onClose={close}>
    <form method="dialog" onSubmit={(event) => event.preventDefault()}>
      <header><h2>Give {bot.name} a voice</h2><button type="button" className="icon-button ml-auto" aria-label="Close voice set-up" onClick={close}><X size={16} /></button></header>
      <div className="crew-fields">
        {!catalog && !problem ? <p className="text-sm text-muted">Loading voice settings...</p>
          : problem || !catalog?.speech.length ? <p role="alert" className="text-sm text-muted">{problem ?? "No voice model is available to this key."}</p>
            : <VoicePicker value={voice} name={bot.name} onChange={(next) => { setVoice(next); void voiceApi.saveBotVoice(bot.id, { voice: next }); }} />}
        {ready && <p className="text-sm">Voice is ready. You can call {bot.name} now.</p>}
      </div>
      <footer><button type="button" className="button primary" disabled={!ready} onClick={startCall}>Start call</button></footer>
    </form>
  </dialog>;
}

/** The strip above the message box while a call is on: who, what it hears or says, mute and hang up. */
export function CallBar({ view }: { view: CrewView }) {
  const state = useCall();
  useEffect(() => { call.update(view); }, [view]);
  useTicker(!!state);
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
  if (!state || state.conversationId !== view.conversationId) return null;
  const words = state.problem ?? (state.caption || (state.phase === "listening" ? "Say something..." : ""));
  const phase = state.muted ? "Muted" : state.holding ? `Release ${holdKeys()} to send` : PHASES[state.phase];
  return <section className="crew-call-bar" aria-label={`Call with ${state.name}`} data-phase={state.phase}
    title={`Hold ${holdKeys()} to talk · Space interrupts · Esc hangs up`}>
    <span className="crew-call-meter" aria-hidden="true">{[0.6, 1, 0.75].map((weight, index) => <span key={index}
      style={{ transform: `scaleY(${state.phase === "listening" || state.phase === "hearing" ? 0.2 + Math.min(1, state.level * weight) * 0.8 : state.phase === "speaking" ? 0.7 : 0.2})` }} />)}</span>
    <div className="min-w-0 flex-1">
      <div className="flex items-baseline gap-2 text-[13px]"><strong>{state.speakerName && state.phase === "speaking" ? state.speakerName : state.name}</strong>
        <span className="text-xs text-muted" aria-live="polite">{phase}</span><span className="text-xs text-muted">{clock((Date.now() - state.startedAt) / 1000)}</span></div>
      <p className={`truncate text-xs ${state.problem ? "text-danger" : "text-muted"}`} aria-live="polite">{words}</p>
    </div>
    {state.problem?.includes("icrophone") && <button type="button" className="button" onClick={() => void call.retryMicrophone()}>Try microphone again</button>}
    {state.phase === "speaking" && <button type="button" className="crew-footer-button" aria-label="Stop reading" title="Stop reading (Space)" onClick={() => call.interrupt()}><Square size={12} /></button>}
    <button type="button" className="crew-footer-button" aria-label={state.muted ? "Unmute" : "Mute"} aria-pressed={state.muted} onClick={() => call.setMuted(!state.muted)}>{state.muted ? <MicOff size={15} /> : <Mic size={15} />}</button>
    <button type="button" className="crew-call-hangup" aria-label={`Hang up on ${state.name}`} title="Hang up (Esc)" onClick={() => void call.hangUp()}><PhoneOff size={15} /></button>
  </section>;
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
  const [open, setOpen] = useState(false);
  const record = records.find((entry) => entry.runIds.at(-1) === turn.id);
  if (!record) return null;
  const length = clock((record.endedAt - record.startedAt) / 1000);
  return <>
    <button type="button" className="crew-call-row" aria-label={`Call with ${record.chatName}, ${length}`} onClick={() => setOpen(true)}>
      <Phone size={13} /><span>Call with {record.chatName}</span><span className="text-muted">{length}</span>
    </button>
    {open && <CallSheet record={record} earlier={view.turns.findIndex((entry) => entry.id === record.runIds[0]) === -1} close={() => setOpen(false)} />}
  </>;
}

function CallSheet({ record, earlier, close }: { record: CallRecord; earlier: boolean; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  const started = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(record.startedAt);
  return <dialog ref={dialog} className="crew-dialog" aria-label={`Call with ${record.chatName}`} onClose={close}>
    <form method="dialog">
      <header><div><p className="text-xs text-muted">Take-turns call · {started} · {clock((record.endedAt - record.startedAt) / 1000)}</p><h2>Call with {record.chatName}</h2></div>
        <button type="button" className="icon-button ml-auto" aria-label="Close" onClick={close}><X size={16} /></button></header>
      <div className="crew-fields">
        {earlier && <p className="text-xs text-muted">Some of this call is in earlier messages.</p>}
        {record.requests.length === 0 ? <p className="text-sm text-muted">Nothing was asked on this call.</p>
          : <section><h3 className="crew-sheet-heading">What you asked</h3><ol className="crew-sheet-list">{record.requests.map((request, index) => <li key={index}>{request}</li>)}</ol></section>}
        {record.approvals.length > 0 && <section><h3 className="crew-sheet-heading">Approvals</h3><ul className="crew-sheet-list">{record.approvals.map((entry, index) =>
          <li key={index}>{entry.outcome === "allowed" ? "Allowed" : "Denied"}: {entry.tool} <span className="text-muted">by voice</span></li>)}</ul></section>}
        <p className="text-xs text-muted">Kept: your requests and {record.chatName}'s answers. Nothing else said on the call is kept.</p>
      </div>
    </form>
  </dialog>;
}


/** The sidebar while a call is on: who, how long, back to the chat, hang up. */
export function CallPresence({ view }: { view: CrewView }) {
  const state = useCall();
  useTicker(!!state);
  if (!state) return null;
  const phase = state.muted ? "Muted" : PHASES[state.phase];
  return <Section title="On a call">
    <div className="crew-row crew-call-presence">
      <button type="button" className="flex min-w-0 flex-1 items-center gap-3 text-left" aria-label={`Back to the call with ${state.name}`} onClick={() => view.select(state.chat)}>
        <span className="crew-call-meter" aria-hidden="true">{[0.5, 0.9, 0.7].map((weight, index) => <span key={index} style={{ transform: `scaleY(${state.phase === "speaking" ? 0.8 : 0.2 + Math.min(1, state.level * weight) * 0.8})` }} />)}</span>
        <span className="crew-row-copy"><strong>{state.name}</strong><span>{phase} · {clock((Date.now() - state.startedAt) / 1000)}</span></span>
      </button>
      <button type="button" className="crew-call-hangup" aria-label={`Hang up on ${state.name}`} onClick={() => void call.hangUp()}><PhoneOff size={14} /></button>
    </div>
  </Section>;
}

/** Listens for the global talk key the native helper reports. */
export function TalkKey() {
  useCrewFeatureEvent("voice", "talk-key", (payload) => {
    const state = (payload as { state?: unknown }).state;
    if (state === "down" || state === "up") talkKey(state, { start: () => void dictation.start(), stop: () => void dictation.stop() });
  });
  return null;
}
