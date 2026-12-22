import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Check, ChevronDown, LoaderCircle, Play, Square } from "lucide-react";
import { VOICE_LANGUAGES, VOICE_OPTIONS, VOICE_SAMPLE, voiceLabel } from "../../../../crew-media.js";
import { IconButton, Popover, useMenu } from "../../../ui/index.js";
import { useMediaSettings } from "./api.js";
import { speaker, useSpeaker } from "./speaker.js";
import { useT } from "../../locales/use-locale.js";

/** Plays a voice's sample, or stops it when it is the one playing. */
function useSample() {
  const settings = useMediaSettings();
  const snapshot = useSpeaker();
  return {
    playing: (voice: string) => snapshot.key === `sample-${voice}`,
    preparing: (voice: string) => snapshot.key === `sample-${voice}` && snapshot.state === "preparing",
    toggle: (voice: string) => {
      if (snapshot.key === `sample-${voice}`) { speaker.stop(); return; }
      void speaker.speak(`sample-${voice}`, VOICE_SAMPLE, { voice, rate: settings.playbackRate, raw: true });
    },
    failed: snapshot.failed?.startsWith("sample-") ? snapshot.problem : null,
  };
}

/**
 * A voice chooser: the current voice on a select-style button and a Preview beside it. The button opens
 * a searchable list of the gateway's voices (30px rows, a sample on hover or focus). `value` null with
 * `allowDefault` means "use the default voice"; with `allowNone` (the app-wide default) it means no voice,
 * so bots without their own voice stay silent until one is chosen.
 */
export function VoicePicker({ value, onChange, name, allowDefault, allowNone, defaultVoice }: {
  value: string | null; onChange: (voice: string | null) => void; name?: string; allowDefault?: boolean; allowNone?: boolean; defaultVoice?: string | null;
}) {
  const t = useT();
  const menu = useMenu();
  const sample = useSample();
  const [query, setQuery] = useState("");
  const listId = useId();
  const list = useRef<HTMLDivElement>(null);
  // The chosen voice is in view when the list opens (the list scrolls, never the page).
  useEffect(() => {
    const box = list.current, row = box?.querySelector<HTMLElement>("[aria-selected=true]");
    if (box && row) box.scrollTop = row.offsetTop - box.offsetTop - box.clientHeight / 2 + row.clientHeight / 2;
  }, [menu.anchor !== null]);
  const matches = useMemo(() => {
    const words = query.trim().toLowerCase().slice(0, 200);
    return VOICE_OPTIONS.filter((voice) => !words || voice.id.includes(words) || VOICE_LANGUAGES[voice.language].toLowerCase().includes(words));
  }, [query]);
  const label = value ? voiceLabel(value) : allowNone ? t("voice.picker.noDefault") : allowDefault && defaultVoice ? t("voice.ui.defaultNamed", { voice: voiceLabel(defaultVoice) }) : allowDefault ? t("voice.picker.default") : t("voice.ui.chooseVoice");
  const heard = value ?? (allowDefault ? defaultVoice ?? null : null);
  const listName = name ? t("voice.picker.listFor", { name }) : t("voice.picker.list");
  const choose = (voice: string | null) => { onChange(voice); menu.close(); setQuery(""); };
  const row = (id: string | null, text: string, detail: string) => {
    const chosen = value === id;
    return <div key={id ?? "default"} role="option" aria-selected={chosen} className="crew-voice-row" data-selected={chosen || undefined}>
      <button type="button" className="crew-voice-choose" onClick={() => choose(id)} aria-label={chosen ? t("voice.picker.current", { label: text }) : text}>
        <span className="crew-voice-check" aria-hidden="true">{chosen && <Check size={14} />}</span>
        <span className="min-w-0 flex-1 truncate">{text}</span>
        <span className="crew-voice-language">{detail}</span>
      </button>
      {id && <IconButton size={24} className="crew-voice-sample" label={sample.playing(id) ? t("voice.picker.stopSample", { label: text }) : t("voice.picker.hearSample", { label: text })}
        icon={sample.preparing(id) ? <LoaderCircle size={13} className="animate-spin" /> : sample.playing(id) ? <Square size={11} className="fill-current" /> : <Play size={13} />} onClick={() => sample.toggle(id)} />}
    </div>;
  };
  return <div className="crew-voice-picker">
    <span className="flex items-center gap-1">
      <button type="button" className="ui-select crew-voice-trigger" aria-haspopup="listbox" aria-expanded={menu.anchor !== null} aria-label={`${listName}: ${label}`}
        onClick={(event) => menu.toggle(event.currentTarget)}>
        <span className="ui-select-value">{label}</span><ChevronDown size={14} aria-hidden="true" className="ui-select-chevron" />
      </button>
      {heard && <IconButton label={sample.playing(heard) ? t("voice.picker.stopSample", { label: voiceLabel(heard) }) : t("voice.ui.preview", { label: voiceLabel(heard) })}
        title={t("voice.ui.previewShort")} icon={sample.preparing(heard) ? <LoaderCircle size={14} className="animate-spin" /> : sample.playing(heard) ? <Square size={12} className="fill-current" /> : <Play size={14} />}
        onClick={() => sample.toggle(heard)} />}
    </span>
    {sample.failed && <p role="alert" className="text-xs text-muted">{sample.failed}</p>}
    {menu.anchor && <Popover anchor={menu.anchor} close={() => { menu.close(); setQuery(""); }} align="start" width={280} label={listName} className="crew-voice-popover">
      <input type="search" className="crew-voice-search" autoFocus aria-label={name ? t("voice.picker.searchFor", { name }) : t("voice.picker.search")} placeholder={t("voice.picker.searchPlaceholder")}
        maxLength={200} aria-controls={listId} value={query} onChange={(event) => setQuery(event.target.value)} />
      <div ref={list} id={listId} role="listbox" aria-label={listName} className="crew-voice-list">
        {allowDefault && !query && row(null, t("voice.picker.default"), defaultVoice ? voiceLabel(defaultVoice) : t("voice.picker.none"))}
        {allowNone && !query && row(null, t("voice.picker.noDefault"), "")}
        {matches.map((voice) => row(voice.id, voice.label, VOICE_LANGUAGES[voice.language]))}
        {matches.length === 0 && <p className="px-2 py-3 text-xs text-muted">{t("voice.picker.noMatch")}</p>}
      </div>
    </Popover>}
  </div>;
}
