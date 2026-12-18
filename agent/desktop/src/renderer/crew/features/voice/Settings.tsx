import { useEffect, useState, type ReactNode } from "react";
import { PLAYBACK_RATES, TURN_PAUSES, VOICE_LANGUAGES, voiceLabel, type MediaSettings, type VoiceLanguage } from "../../../../crew-media.js";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { problemText, saveSettings, useMediaCatalog, useMediaSettings, voiceApi } from "./api.js";
import { VoicePicker } from "./VoicePicker.js";
import { useT } from "../../locales/use-locale.js";

export const rateLabel = (rate: number) => `${rate}×`;

/** A labeled select of a settings row. */
export function Choice<T extends string | number>({ label, value, options, onChange }: { label: string; value: T; options: readonly { value: T; label: string }[]; onChange: (value: T) => void }) {
  return <select className="crew-select" aria-label={label} value={String(value)}
    onChange={(event) => { const picked = options.find((option) => String(option.value) === event.target.value); if (picked) onChange(picked.value); }}>
    {options.map((option) => <option key={String(option.value)} value={String(option.value)}>{option.label}</option>)}
  </select>;
}

export function Switch({ label, checked, onChange, disabled }: { label: string; checked: boolean; onChange: (checked: boolean) => void; disabled?: boolean }) {
  return <input type="checkbox" role="switch" aria-label={label} className="browser-access-switch" checked={checked} disabled={disabled} onChange={(event) => onChange(event.target.checked)} />;
}

function useSave(): [(patch: Partial<MediaSettings>) => void, string | null] {
  const [problem, setProblem] = useState<string | null>(null);
  return [(patch) => { setProblem(null); void saveSettings(patch).catch((error) => setProblem(problemText(error))); }, problem];
}

function ModelChoice({ label, value, models, automatic, onChange }: { label: string; value: string | null; models: string[] | undefined; automatic: string; onChange: (value: string | null) => void }) {
  const modelName = useModelName();
  const listed = models ?? [];
  const options = [{ value: "", label: automatic }, ...listed.map((id) => ({ value: id, label: modelName(id) })),
    ...(value && !listed.includes(value) ? [{ value, label: `${modelName(value)} (not available)` }] : [])];
  return <Choice label={label} value={value ?? ""} options={options} onChange={(next) => onChange(next === "" ? null : next)} />;
}

/** Settings > Voice: the voice model and default voice, speed, voice notes and calls. */
export function VoiceSettings() {
  const settings = useMediaSettings();
  const { catalog, problem } = useMediaCatalog();
  const [save, saveProblem] = useSave();
  const modelName = useModelName();
  const speech = settings.speechModel ?? catalog?.speech[0];
  const status = !catalog ? problem ?? "Checking the voice models..." : !catalog.speech.length ? "No voice model is available to this key."
    : `Ready · voices by ${speech ? modelName(speech) : "the gateway"}${settings.defaultVoice ? `, default ${voiceLabel(settings.defaultVoice)}` : ""}`;
  return <div className="space-y-6">
    <p className="text-xs text-muted" role="status">{status}</p>
    <SettingsGroup title="Speaking">
      <SettingsRow title="Voice model" description="Read aloud, voice notes and calls use it.">
        <ModelChoice label="Voice model" value={settings.speechModel} models={catalog?.speech} automatic="Automatic" onChange={(speechModel) => save({ speechModel })} />
      </SettingsRow>
      <SettingsRow title="Default voice" description="Bots without their own voice speak in it." />
      <div className="pb-3"><VoicePicker value={settings.defaultVoice} onChange={(defaultVoice) => save({ defaultVoice })} /></div>
      <SettingsRow title="Playback speed">
        <Choice label="Playback speed" value={settings.playbackRate} options={PLAYBACK_RATES.map((rate) => ({ value: rate, label: rateLabel(rate) }))} onChange={(playbackRate) => save({ playbackRate })} />
      </SettingsRow>
      <SettingsRow title="Voice note with every reply" description="Each bot also sends its reply as a short voice note. A bot can override it.">
        <Switch label="Voice note with every reply" checked={settings.everyReplyNote} onChange={(everyReplyNote) => save({ everyReplyNote })} />
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title="Hearing">
      <SettingsRow title="Speech recognition model" description="Dictation and calls use it.">
        <ModelChoice label="Speech recognition model" value={settings.transcriptionModel} models={catalog?.transcription} automatic="Automatic" onChange={(transcriptionModel) => save({ transcriptionModel })} />
      </SettingsRow>
      <SettingsRow title="Language you speak">
        <Choice label="Language you speak" value={settings.language ?? ""} options={[{ value: "", label: "Model default (English)" }, ...Object.entries(VOICE_LANGUAGES).map(([value, label]) => ({ value, label }))]}
          onChange={(language) => save({ language: (language || null) as VoiceLanguage | null })} />
      </SettingsRow>
      <SettingsRow title="Wait after you stop talking" description="The quiet that ends your turn in a call.">
        <Choice label="Wait after you stop talking" value={settings.turnPause} options={TURN_PAUSES.map((pause) => ({ value: pause, label: `${pause} s` }))} onChange={(turnPause) => save({ turnPause })} />
      </SettingsRow>
      <SettingsRow title="Check voice" description="Speaks a short line and hears it back through the gateway.">
        <TestButton run={() => voiceApi.testVoice()} />
      </SettingsRow>
      <SettingsRow title="Microphone" description="Dictation (⌘D) and calls record here and send the clip to the gateway to be transcribed.">
        <button type="button" className="button" onClick={() => void voiceApi.openMicrophoneSettings()}>Open System Settings</button>
      </SettingsRow>
      <TalkAnywhereRow on={settings.talkAnywhere} save={save} />
    </SettingsGroup>
    {saveProblem && <p role="alert" className="text-xs text-danger">{saveProblem}</p>}
  </div>;
}

/** The talk key from any app, heard by the native key helper; without it, the app window's own keys say what still works. */
function TalkAnywhereRow({ on, save }: { on: boolean; save: (patch: Partial<MediaSettings>) => void }) {
  const t = useT();
  const [available, setAvailable] = useState<boolean | null>(null);
  useEffect(() => { void voiceApi.talkKeyAvailable().then(setAvailable, () => setAvailable(false)); }, []);
  const title = t("voice.talkAnywhere.title");
  return <SettingsRow title={title} description={available === false ? t("voice.talkAnywhere.unavailable") : t("voice.talkAnywhere.description")}>
    <Switch label={title} checked={on && available !== false} disabled={available !== true} onChange={(talkAnywhere) => save({ talkAnywhere })} />
  </SettingsRow>;
}

function TestButton({ run }: { run: () => Promise<string> }) {
  const [result, setResult] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  return <span className="flex items-center gap-2">
    {result && <span role="status" className="text-xs text-muted">{result}</span>}
    <button type="button" className="button" disabled={testing} onClick={() => { setTesting(true); void run().then(setResult, (error) => setResult(problemText(error))).finally(() => setTesting(false)); }}>{testing ? "Testing..." : "Test"}</button>
  </span>;
}

/** Settings > Images and video: which models bots make pictures and clips with, and how many. */
export function MediaGenerationSettings() {
  const settings = useMediaSettings();
  const { catalog, problem } = useMediaCatalog();
  const [save, saveProblem] = useSave();
  const modelName = useModelName();
  const line = (models: string[] | undefined, chosen: string | null, what: string): ReactNode => !catalog ? problem ?? "Checking..."
    : catalog.problem ? `Could not read the model list: ${catalog.problem}` : !models?.length ? `Not set up: no ${what} model is available to this key.`
      : chosen ? `Ready · ${what}s are made with ${modelName(chosen)}` : "Ready · each request uses the best listed model";
  const [spent, setSpent] = useState<number | null>(null);
  useEffect(() => { void voiceApi.clipSpend().then((spend) => setSpent(Math.round(spend.usd * 100)), () => {}); }, []);
  const count = (max: number) => Array.from({ length: max }, (_, index) => ({ value: index + 1, label: String(index + 1) }));
  return <div className="space-y-6">
    <SettingsGroup title="Images">
      <p className="pt-2 text-xs text-muted" role="status">{line(catalog?.image, settings.imageModel, "image")}</p>
      <SettingsRow title="Image model" description="Bots and bot avatars use it.">
        <ModelChoice label="Image model" value={settings.imageModel} models={catalog?.image} automatic="Automatic" onChange={(imageModel) => save({ imageModel })} />
      </SettingsRow>
      <SettingsRow title="Detail" description="For models that take a quality; higher costs more.">
        <Choice label="Image detail" value={settings.imageQuality} onChange={(imageQuality) => save({ imageQuality })}
          options={[{ value: "auto", label: "Automatic" }, { value: "low", label: "Low" }, { value: "medium", label: "Medium" }, { value: "high", label: "High" }]} />
      </SettingsRow>
      <SettingsRow title="Images per reply">
        <Choice label="Images per reply" value={settings.imagesPerReply} options={count(10)} onChange={(imagesPerReply) => save({ imagesPerReply })} />
      </SettingsRow>
      <SettingsRow title="Messages with pictures" description="Go to this model when a bot's own model cannot see pictures.">
        <ModelChoice label="Model for messages with pictures" value={settings.pictureModel} models={catalog?.seeing} automatic="Automatic" onChange={(pictureModel) => save({ pictureModel })} />
      </SettingsRow>
      <SettingsRow title="Check the image model" description="Makes one small test picture."><TestButton run={() => voiceApi.testImages()} /></SettingsRow>
    </SettingsGroup>
    <SettingsGroup title="Video clips">
      <p className="pt-2 text-xs text-muted" role="status">{line(catalog?.video, settings.videoModel, "clip")}</p>
      <SettingsRow title="Video model" description="Clips cost credits; a bot never remakes a failed clip without asking.">
        <ModelChoice label="Video model" value={settings.videoModel} models={catalog?.video} automatic="Automatic" onChange={(videoModel) => save({ videoModel })} />
      </SettingsRow>
      <SettingsRow title="Clips per reply">
        <Choice label="Clips per reply" value={settings.clipsPerReply} options={count(30)} onChange={(clipsPerReply) => save({ clipsPerReply })} />
      </SettingsRow>
      <SettingsRow title="Daily limit" description={spent === null ? "Credits bots may spend on clips each day." : `Credits bots may spend on clips each day. Spent today: ${spent} credits.`}>
        <Choice label="Daily clip limit" value={settings.videoDailyCredits} onChange={(videoDailyCredits) => save({ videoDailyCredits })}
          options={[...new Set([100, 500, 1_000, 2_000, 5_000, 10_000, settings.videoDailyCredits])].sort((a, b) => a - b).map((value) => ({ value, label: `${value.toLocaleString()} credits` }))} />
      </SettingsRow>
      <SettingsRow title="Check the video model" description="Asks the clips service; no clip is made."><TestButton run={() => voiceApi.testVideo()} /></SettingsRow>
    </SettingsGroup>
    {saveProblem && <p role="alert" className="text-xs text-danger">{saveProblem}</p>}
  </div>;
}
