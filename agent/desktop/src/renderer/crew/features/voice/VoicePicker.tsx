import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Check, LoaderCircle, Play, Square } from "lucide-react";
import { VOICE_LANGUAGES, VOICE_OPTIONS, VOICE_SAMPLE, voiceLabel } from "../../../../crew-media.js";
import { useMediaSettings } from "./api.js";
import { speaker, useSpeaker } from "./speaker.js";
import { useT } from "../../locales/use-locale.js";

/**
 * A searchable list of the gateway's voices with a sample per voice. `value` null with
 * `allowDefault` means "use the default voice".
 */
export function VoicePicker({ value, onChange, name, allowDefault, defaultVoice }: {
  value: string | null; onChange: (voice: string | null) => void; name?: string; allowDefault?: boolean; defaultVoice?: string | null;
}) {
  const [query, setQuery] = useState("");
  const t = useT();
  const settings = useMediaSettings();
  const snapshot = useSpeaker();
  const listId = useId();
  const list = useRef<HTMLDivElement>(null);
  // The chosen voice is in view when the picker opens (the list scrolls, never the page).
  useEffect(() => {
    const box = list.current, row = box?.querySelector<HTMLElement>("[aria-selected=true]");
    if (box && row) box.scrollTop = row.offsetTop - box.clientHeight / 2 + row.clientHeight / 2;
  }, []);
  const matches = useMemo(() => {
    const words = query.trim().toLowerCase().slice(0, 200);
    return VOICE_OPTIONS.filter((voice) => !words || voice.id.includes(words) || VOICE_LANGUAGES[voice.language].toLowerCase().includes(words));
  }, [query]);
  const sample = (voice: string) => {
    const key = `sample-${voice}`;
    if (snapshot.key === key) { speaker.stop(); return; }
    void speaker.speak(key, VOICE_SAMPLE, { voice, rate: settings.playbackRate, raw: true });
  };
  const row = (id: string | null, label: string, detail: string) => {
    const chosen = value === id;
    const key = id ? `sample-${id}` : null;
    const playing = key !== null && snapshot.key === key;
    return <div key={id ?? "default"} role="option" aria-selected={chosen} className="crew-voice-row" data-selected={chosen || undefined}>
      <button type="button" className="crew-voice-choose" onClick={() => onChange(id)} aria-label={chosen ? t("voice.picker.current", { label }) : label}>
        <span className="crew-voice-check">{chosen && <Check size={13} />}</span>
        <span className="min-w-0 flex-1 truncate">{label}</span>
        <span className="text-xs text-muted">{detail}</span>
      </button>
      {id && <button type="button" className="crew-footer-button" aria-label={playing ? t("voice.picker.stopSample", { label }) : t("voice.picker.hearSample", { label })} onClick={() => sample(id)}>
        {playing ? snapshot.state === "preparing" ? <LoaderCircle size={13} className="animate-spin" /> : <Square size={11} /> : <Play size={13} />}
      </button>}
    </div>;
  };
  const failed = snapshot.failed?.startsWith("sample-") ? snapshot.problem : null;
  return <div className="crew-voice-picker">
    <input type="search" className="crew-voice-search" aria-label={name ? t("voice.picker.searchFor", { name }) : t("voice.picker.search")} placeholder={t("voice.picker.searchPlaceholder")} maxLength={200}
      aria-controls={listId} value={query} onChange={(event) => setQuery(event.target.value)} />
    <div ref={list} id={listId} role="listbox" aria-label={name ? t("voice.picker.listFor", { name }) : t("voice.picker.list")} className="crew-voice-list">
      {allowDefault && !query && row(null, t("voice.picker.default"), defaultVoice ? voiceLabel(defaultVoice) : t("voice.picker.none"))}
      {matches.map((voice) => row(voice.id, voice.label, VOICE_LANGUAGES[voice.language]))}
      {matches.length === 0 && <p className="px-3 py-4 text-xs text-muted">{t("voice.picker.noMatch")}</p>}
    </div>
    {failed && <p role="alert" className="text-xs text-danger">{failed}</p>}
  </div>;
}
