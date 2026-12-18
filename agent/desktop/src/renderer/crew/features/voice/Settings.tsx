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
  const t = useT();
  const listed = models ?? [];
  const options = [{ value: "", label: automatic }, ...listed.map((id) => ({ value: id, label: modelName(id) })),
    ...(value && !listed.includes(value) ? [{ value, label: t("voice.common.notAvailable", { model: modelName(value) }) }] : [])];
  return <Choice label={label} value={value ?? ""} options={options} onChange={(next) => onChange(next === "" ? null : next)} />;
}

/** Settings > Voice: the voice model and default voice, speed, voice notes and calls. */
export function VoiceSettings() {
  const settings = useMediaSettings();
  const { catalog, problem } = useMediaCatalog();
  const [save, saveProblem] = useSave();
  const modelName = useModelName();
  const t = useT();
  const speech = settings.speechModel ?? catalog?.speech[0];
  const by = speech ? modelName(speech) : t("voice.settings.gateway");
  const status = !catalog ? problem ?? t("voice.settings.checking") : !catalog.speech.length ? t("voice.settings.noModel")
    : settings.defaultVoice ? t("voice.settings.readyDefault", { model: by, voice: voiceLabel(settings.defaultVoice) }) : t("voice.settings.ready", { model: by });
  return <div className="space-y-6">
    <p className="text-xs text-muted" role="status">{status}</p>
    <SettingsGroup title={t("voice.bot.speaking")}>
      <SettingsRow title={t("voice.settings.voiceModel")} description={t("voice.settings.voiceModelHint")}>
        <ModelChoice label={t("voice.settings.voiceModel")} value={settings.speechModel} models={catalog?.speech} automatic={t("voice.common.automatic")} onChange={(speechModel) => save({ speechModel })} />
      </SettingsRow>
      <SettingsRow title={t("voice.picker.default")} description={t("voice.settings.defaultVoiceHint")} />
      <div className="pb-3"><VoicePicker value={settings.defaultVoice} onChange={(defaultVoice) => save({ defaultVoice })} /></div>
      <SettingsRow title={t("voice.bot.speed")}>
        <Choice label={t("voice.bot.speed")} value={settings.playbackRate} options={PLAYBACK_RATES.map((rate) => ({ value: rate, label: rateLabel(rate) }))} onChange={(playbackRate) => save({ playbackRate })} />
      </SettingsRow>
      <SettingsRow title={t("voice.bot.everyReply")} description={t("voice.settings.everyReplyHint")}>
        <Switch label={t("voice.bot.everyReply")} checked={settings.everyReplyNote} onChange={(everyReplyNote) => save({ everyReplyNote })} />
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("voice.settings.hearing")}>
      <SettingsRow title={t("voice.settings.recognition")} description={t("voice.settings.recognitionHint")}>
        <ModelChoice label={t("voice.settings.recognition")} value={settings.transcriptionModel} models={catalog?.transcription} automatic={t("voice.common.automatic")} onChange={(transcriptionModel) => save({ transcriptionModel })} />
      </SettingsRow>
      <SettingsRow title={t("voice.settings.language")}>
        <Choice label={t("voice.settings.language")} value={settings.language ?? ""} options={[{ value: "", label: t("voice.settings.languageDefault") }, ...Object.entries(VOICE_LANGUAGES).map(([value, label]) => ({ value, label }))]}
          onChange={(language) => save({ language: (language || null) as VoiceLanguage | null })} />
      </SettingsRow>
      <SettingsRow title={t("voice.settings.pause")} description={t("voice.settings.pauseHint")}>
        <Choice label={t("voice.settings.pause")} value={settings.turnPause} options={TURN_PAUSES.map((pause) => ({ value: pause, label: t("voice.common.seconds", { seconds: pause }) }))} onChange={(turnPause) => save({ turnPause })} />
      </SettingsRow>
      <SettingsRow title={t("voice.settings.check")} description={t("voice.settings.checkHint")}>
        <TestButton run={() => voiceApi.testVoice()} />
      </SettingsRow>
      <SettingsRow title={t("voice.settings.microphone")} description={t("voice.settings.microphoneHint")}>
        <button type="button" className="button" onClick={() => void voiceApi.openMicrophoneSettings()}>{t("voice.settings.openSystem")}</button>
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
  const t = useT();
  return <span className="flex items-center gap-2">
    {result && <span role="status" className="text-xs text-muted">{result}</span>}
    <button type="button" className="button" disabled={testing} onClick={() => { setTesting(true); void run().then(setResult, (error) => setResult(problemText(error))).finally(() => setTesting(false)); }}>{testing ? t("voice.settings.testing") : t("voice.settings.test")}</button>
  </span>;
}

/** Settings > Images and video: which models bots make pictures and clips with, and how many. */
export function MediaGenerationSettings() {
  const settings = useMediaSettings();
  const { catalog, problem } = useMediaCatalog();
  const [save, saveProblem] = useSave();
  const modelName = useModelName();
  const t = useT();
  const line = (models: string[] | undefined, chosen: string | null, what: "image" | "clip"): ReactNode => !catalog ? problem ?? t("voice.mediaSettings.checking")
    : catalog.problem ? t("voice.mediaSettings.listFailed", { problem: catalog.problem }) : !models?.length ? t(what === "image" ? "voice.mediaSettings.noImage" : "voice.mediaSettings.noClip")
      : chosen ? t(what === "image" ? "voice.mediaSettings.imagesWith" : "voice.mediaSettings.clipsWith", { model: modelName(chosen) }) : t("voice.mediaSettings.best");
  const [spent, setSpent] = useState<number | null>(null);
  useEffect(() => { void voiceApi.clipSpend().then((spend) => setSpent(Math.round(spend.usd * 100)), () => {}); }, []);
  const count = (max: number) => Array.from({ length: max }, (_, index) => ({ value: index + 1, label: String(index + 1) }));
  return <div className="space-y-6">
    <SettingsGroup title={t("voice.mediaSettings.images")}>
      <p className="pt-2 text-xs text-muted" role="status">{line(catalog?.image, settings.imageModel, "image")}</p>
      <SettingsRow title={t("voice.bot.imageModel")} description={t("voice.mediaSettings.imageModelHint")}>
        <ModelChoice label={t("voice.bot.imageModel")} value={settings.imageModel} models={catalog?.image} automatic={t("voice.common.automatic")} onChange={(imageModel) => save({ imageModel })} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.detail")} description={t("voice.mediaSettings.detailHint")}>
        <Choice label={t("voice.mediaSettings.imageDetail")} value={settings.imageQuality} onChange={(imageQuality) => save({ imageQuality })}
          options={[{ value: "auto", label: t("voice.common.automatic") }, { value: "low", label: t("voice.mediaSettings.low") }, { value: "medium", label: t("voice.mediaSettings.medium") }, { value: "high", label: t("voice.mediaSettings.high") }]} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.imagesPerReply")}>
        <Choice label={t("voice.mediaSettings.imagesPerReply")} value={settings.imagesPerReply} options={count(10)} onChange={(imagesPerReply) => save({ imagesPerReply })} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.pictures")} description={t("voice.mediaSettings.picturesHint")}>
        <ModelChoice label={t("voice.mediaSettings.picturesModel")} value={settings.pictureModel} models={catalog?.seeing} automatic={t("voice.common.automatic")} onChange={(pictureModel) => save({ pictureModel })} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.checkImage")} description={t("voice.mediaSettings.checkImageHint")}><TestButton run={() => voiceApi.testImages()} /></SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("voice.mediaSettings.clips")}>
      <p className="pt-2 text-xs text-muted" role="status">{line(catalog?.video, settings.videoModel, "clip")}</p>
      <SettingsRow title={t("voice.bot.videoModel")} description={t("voice.mediaSettings.videoModelHint")}>
        <ModelChoice label={t("voice.bot.videoModel")} value={settings.videoModel} models={catalog?.video} automatic={t("voice.common.automatic")} onChange={(videoModel) => save({ videoModel })} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.clipsPerReply")}>
        <Choice label={t("voice.mediaSettings.clipsPerReply")} value={settings.clipsPerReply} options={count(30)} onChange={(clipsPerReply) => save({ clipsPerReply })} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.dailyLimit")} description={spent === null ? t("voice.mediaSettings.dailyLimitHint") : t("voice.mediaSettings.dailyLimitSpent", { count: spent })}>
        <Choice label={t("voice.mediaSettings.dailyClipLimit")} value={settings.videoDailyCredits} onChange={(videoDailyCredits) => save({ videoDailyCredits })}
          options={[...new Set([100, 500, 1_000, 2_000, 5_000, 10_000, settings.videoDailyCredits])].sort((a, b) => a - b).map((value) => ({ value, label: t("voice.common.credits", { count: value }) }))} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.checkVideo")} description={t("voice.mediaSettings.checkVideoHint")}><TestButton run={() => voiceApi.testVideo()} /></SettingsRow>
    </SettingsGroup>
    {saveProblem && <p role="alert" className="text-xs text-danger">{saveProblem}</p>}
  </div>;
}
