import { useEffect, useState } from "react";
import { CALL_IDLE_MINUTES, PLAYBACK_RATES, TURN_PAUSES, VOICE_LANGUAGES, type MediaSettings, type VoiceLanguage } from "../../../../crew-media.js";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { Button, creditsLabel, Select, Switch as UiSwitch, useUiText } from "../../../ui/index.js";
import { problemText, saveSettings, useMediaCatalog, useMediaSettings, voiceApi } from "./api.js";
import { VoicePicker } from "./VoicePicker.js";
import type { CrewView } from "../../slots/types.js";
import { botVoiceOf } from "./api.js";
import { useMicrophones } from "./microphone.js";
import { useT } from "../../locales/use-locale.js";
import { technicalNow } from "../../discovery/gates.js";

export const rateLabel = (rate: number) => `${rate}×`;

/** A labeled select of a settings row: the shared Select, one width in every row. */
export function Choice<T extends string | number>({ label, value, options, onChange, id }: { label: string; value: T; options: readonly { value: T; label: string }[]; onChange: (value: T) => void; id?: string }) {
  return <Select className="crew-choice" id={id} label={label} value={String(value)} options={options.map((option) => ({ value: String(option.value), label: option.label }))}
    onChange={(next) => { const picked = options.find((option) => String(option.value) === next); if (picked) onChange(picked.value); }} />;
}

export function Switch({ label, checked, onChange, disabled }: { label: string; checked: boolean; onChange: (checked: boolean) => void; disabled?: boolean }) {
  return <UiSwitch label={label} checked={checked} disabled={disabled} onChange={(event) => onChange(event.target.checked)} />;
}

/** A settings row whose value is plain text on the right, such as the status of a section. */
function StatusRow({ title, value }: { title: string; value: string }) {
  return <SettingsRow title={title}><span role="status" className="crew-setting-value">{value}</span></SettingsRow>;
}

function useSave(): [(patch: Partial<MediaSettings>) => void, string | null] {
  const [problem, setProblem] = useState<string | null>(null);
  return [(patch) => { setProblem(null); void saveSettings(patch).catch((error) => { console.warn(`[voice] save settings: ${problemText(error)}`); setProblem(problemText(error)); }); }, problem];
}

function ModelChoice({ label, value, models, automatic, onChange, perSecond }: { label: string; value: string | null; models: string[] | undefined; automatic: string; onChange: (value: string | null) => void; perSecond?: Record<string, number> }) {
  const modelName = useModelName();
  const t = useT();
  const words = useUiText();
  const listed = models ?? [];
  const priced = (id: string) => perSecond?.[id] === undefined ? modelName(id) : `${modelName(id)} · ${t("voice.settings.perSecond", { amount: creditsLabel(perSecond[id]!, undefined, words) })}`;
  const options = [{ value: "", label: automatic }, ...listed.map((id) => ({ value: id, label: priced(id) })),
    ...(value && !listed.includes(value) ? [{ value, label: t("voice.common.notAvailable", { model: modelName(value) }) }] : [])];
  return <Choice label={label} value={value ?? ""} options={options} onChange={(next) => onChange(next === "" ? null : next)} />;
}

/** Settings > Voice: the voice model and default voice, speed, voice notes and calls. */
export function VoiceSettings({ view }: { view?: CrewView }) {
  const settings = useMediaSettings();
  const { catalog, problem } = useMediaCatalog();
  const [save, saveProblem] = useSave();
  const t = useT();
  useEffect(() => { if (problem) console.warn(`[voice] catalog: ${problem}`); }, [problem]);
  const technical = technicalNow();
  const status = !catalog ? problem ? t("voice.ui.unavailable") : t("voice.mediaSettings.checking") : !catalog.speech.length ? t("voice.ui.notSetUp") : t("voice.ui.ready");
  return <div className="space-y-6">
    <SettingsGroup title={t("voice.bot.speaking")}>
      <StatusRow title={t("voice.ui.status")} value={status} />
      {/* Which models speak and hear is an expert choice (Advanced mode); Automatic is right for most people. */}
      {technical && <SettingsRow title={t("voice.settings.voiceModel")} description={t("voice.settings.voiceModelHint")}>
        <ModelChoice label={t("voice.settings.voiceModel")} value={settings.speechModel} models={catalog?.speech} automatic={t("voice.common.automatic")} onChange={(speechModel) => save({ speechModel })} />
      </SettingsRow>}
      <SettingsRow title={t("voice.picker.default")} description={defaultVoiceLine(settings, view, t)}>
        <VoicePicker value={settings.defaultVoice} allowNone onChange={(defaultVoice) => save({ defaultVoice })} />
      </SettingsRow>
      <SettingsRow title={t("voice.bot.speed")}>
        <Choice label={t("voice.bot.speed")} value={settings.playbackRate} options={PLAYBACK_RATES.map((rate) => ({ value: rate, label: rateLabel(rate) }))} onChange={(playbackRate) => save({ playbackRate })} />
      </SettingsRow>
      <SettingsRow title={t("voice.bot.everyReply")} description={t("voice.settings.everyReplyHint")}>
        <Switch label={t("voice.bot.everyReply")} checked={settings.everyReplyNote} onChange={(everyReplyNote) => save({ everyReplyNote })} />
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("voice.settings.hearing")}>
      {technical && <SettingsRow title={t("voice.settings.recognition")} description={t("voice.settings.recognitionHint")}>
        <ModelChoice label={t("voice.settings.recognition")} value={settings.transcriptionModel} models={catalog?.transcription} automatic={t("voice.common.automatic")} onChange={(transcriptionModel) => save({ transcriptionModel })} />
      </SettingsRow>}
      <SettingsRow title={t("voice.settings.language")}>
        <Choice label={t("voice.settings.language")} value={settings.language ?? ""} options={[{ value: "", label: t("voice.settings.languageDefault") }, ...Object.entries(VOICE_LANGUAGES).map(([value, label]) => ({ value, label }))]}
          onChange={(language) => save({ language: (language || null) as VoiceLanguage | null })} />
      </SettingsRow>
      {technical && <SettingsRow title={t("voice.settings.pause")} description={t("voice.settings.pauseHint")}>
        <Choice label={t("voice.settings.pause")} value={settings.turnPause} options={TURN_PAUSES.map((pause) => ({ value: pause, label: t("voice.common.seconds", { seconds: pause }) }))} onChange={(turnPause) => save({ turnPause })} />
      </SettingsRow>}
      <SettingsRow title={t("voice.settings.callIdle")} description={t("voice.settings.callIdleHint")}>
        <Choice label={t("voice.settings.callIdle")} value={settings.callIdleMinutes}
          options={CALL_IDLE_MINUTES.map((minutes) => ({ value: minutes, label: minutes ? t("voice.settings.minutes", { minutes }) : t("voice.settings.never") }))} onChange={(callIdleMinutes) => save({ callIdleMinutes })} />
      </SettingsRow>
      <SettingsRow title={t("voice.settings.readTyped")} description={t("voice.settings.readTypedHint")}>
        <Switch label={t("voice.settings.readTyped")} checked={settings.readTypedOnCall} onChange={(readTypedOnCall) => save({ readTypedOnCall })} />
      </SettingsRow>
      <SettingsRow title={t("voice.settings.check")} description={t("voice.settings.checkHint")}>
        <TestButton run={() => voiceApi.testVoice().then((result) => t("voice.ui.voiceWorks", { heard: result.heard || t("voice.ui.nothing") }))} />
      </SettingsRow>
      <SettingsRow title={t("voice.settings.microphone")} description={t("voice.settings.microphoneHint")}>
        <span className="flex flex-wrap items-center justify-end gap-2">
          <MicrophoneChoice settings={settings} save={save} />
          <Button size="sm" onClick={() => void voiceApi.openMicrophoneSettings()}>{t("voice.settings.openSystem")}</Button>
        </span>
      </SettingsRow>
      <TalkAnywhereRow on={settings.talkAnywhere} save={save} />
    </SettingsGroup>
    {saveProblem && <p role="alert" className="text-xs text-danger">{t("voice.ui.saveFailed")}</p>}
  </div>;
}

/** Who the default voice reaches: every bot, or all but those with their own voice (named); none when it is cleared. */
function defaultVoiceLine(settings: MediaSettings, view: CrewView | undefined, t: ReturnType<typeof useT>): string {
  if (!settings.defaultVoice) return t("voice.settings.noDefaultHint");
  if (!view) return t("voice.settings.defaultVoiceHint");
  const own = view.roster.bots.filter((bot) => botVoiceOf(bot).voice);
  return own.length ? t("voice.settings.ownKeep", { names: new Intl.ListFormat(undefined, { type: "conjunction" }).format(own.map((bot) => bot.name)) }) : t("voice.settings.everyBot");
}

/** Which microphone records: System default first, then this computer's microphones; a chosen one that is unplugged stays listed as not connected. */
function MicrophoneChoice({ settings, save }: { settings: MediaSettings; save: (patch: Partial<MediaSettings>) => void }) {
  const t = useT();
  const devices = useMicrophones();
  const options = [{ value: "", label: t("voice.settings.systemDefault") },
    ...(devices ?? []).map((device, index) => ({ value: device.deviceId, label: device.label || t("voice.settings.micNumber", { number: index + 1 }) })),
    ...(devices && settings.microphone && !devices.some((device) => device.deviceId === settings.microphone)
      ? [{ value: settings.microphone, label: t("voice.settings.micDisconnected", { name: settings.microphoneLabel || t("voice.settings.microphone") }) }] : [])];
  return <Choice label={t("voice.settings.microphone")} value={settings.microphone ?? ""} options={options}
    onChange={(id) => save(id ? { microphone: id, microphoneLabel: devices?.find((device) => device.deviceId === id)?.label || null } : { microphone: null, microphoneLabel: null })} />;
}

/** The talk key from any app, heard by the native key helper; without it, the app window's own keys say what still works. */
function TalkAnywhereRow({ on, save }: { on: boolean; save: (patch: Partial<MediaSettings>) => void }) {
  const t = useT();
  const [available, setAvailable] = useState<boolean | null>(null);
  useEffect(() => { void voiceApi.talkKeyAvailable().then(setAvailable, () => setAvailable(false)); }, []);
  const title = t("voice.talkAnywhere.title");
  return <SettingsRow title={title} description={available === false ? t("voice.talkAnywhere.unavailable") : t("voice.talk.describe")}>
    <Switch label={title} checked={on && available !== false} disabled={available !== true} onChange={(talkAnywhere) => save({ talkAnywhere })} />
  </SettingsRow>;
}

function TestButton({ run }: { run: () => Promise<string> }) {
  const [result, setResult] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  const t = useT();
  return <span className="flex items-center gap-2">
    {result && <span role="status" className="crew-setting-value">{result}</span>}
    <Button size="sm" disabled={testing} onClick={() => { setTesting(true); setResult(null); void run().then(setResult, (error) => { console.warn(`[voice] test: ${problemText(error)}`); setResult(t("voice.ui.testFailed")); }).finally(() => setTesting(false)); }}>
      {testing ? t("voice.settings.testing") : t("voice.settings.test")}</Button>
  </span>;
}

/** Settings > Images and video: which models bots make pictures and clips with, and how many. */
export function MediaGenerationSettings() {
  const settings = useMediaSettings();
  const { catalog, problem } = useMediaCatalog();
  const [save, saveProblem] = useSave();
  const modelName = useModelName();
  const t = useT();
  const words = useUiText();
  useEffect(() => { if (problem || catalog?.problem) console.warn(`[voice] media catalog: ${problem ?? catalog?.problem}`); }, [problem, catalog?.problem]);
  const status = (models: string[] | undefined) => !catalog ? problem ? t("voice.ui.unavailable") : t("voice.mediaSettings.checking")
    : catalog.problem ? t("voice.ui.unavailable") : !models?.length ? t("voice.ui.notSetUp") : t("voice.ui.ready");
  const [spent, setSpent] = useState<number | null>(null);
  useEffect(() => { void voiceApi.clipSpend().then((spend) => setSpent(Math.round(spend.usd * 100)), () => {}); }, []);
  const count = (max: number) => Array.from({ length: max }, (_, index) => ({ value: index + 1, label: String(index + 1) }));
  return <div className="space-y-6">
    <SettingsGroup title={t("voice.mediaSettings.images")}>
      <StatusRow title={t("voice.ui.status")} value={status(catalog?.image)} />
      <SettingsRow title={t("voice.bot.imageModel")} description={t("voice.mediaSettings.imageModelHint")}>
        <ModelChoice label={t("voice.bot.imageModel")} value={settings.imageModel} models={catalog?.image} automatic={t("voice.common.automatic")} onChange={(imageModel) => save({ imageModel })} />
      </SettingsRow>
      <SettingsRow title={t("voice.settings.backupImage")} description={t("voice.settings.backupImageHint")}>
        <ModelChoice label={t("voice.settings.backupImage")} value={settings.backupImageModel} models={catalog?.image} automatic={t("voice.picker.none")} onChange={(backupImageModel) => save({ backupImageModel })} />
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
      <SettingsRow title={t("voice.mediaSettings.checkImage")} description={t("voice.mediaSettings.checkImageHint")}><TestButton run={() => voiceApi.testImages().then((result) => t("voice.ui.imagesWork", { model: modelName(result.model) }))} /></SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("voice.mediaSettings.clips")}>
      <StatusRow title={t("voice.ui.status")} value={status(catalog?.video)} />
      <SettingsRow title={t("voice.bot.videoModel")}>
        <ModelChoice label={t("voice.bot.videoModel")} value={settings.videoModel} models={catalog?.video} perSecond={catalog?.videoCreditsPerSecond} automatic={t("voice.common.automatic")} onChange={(videoModel) => save({ videoModel })} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.clipsPerReply")}>
        <Choice label={t("voice.mediaSettings.clipsPerReply")} value={settings.clipsPerReply} options={count(30)} onChange={(clipsPerReply) => save({ clipsPerReply })} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.dailyLimit")} description={spent === null ? t("voice.mediaSettings.dailyLimitHint") : t("voice.ui.dailyLimitSpent", { amount: creditsLabel(spent, undefined, words) })}>
        <Choice label={t("voice.mediaSettings.dailyClipLimit")} value={settings.videoDailyCredits} onChange={(videoDailyCredits) => save({ videoDailyCredits })}
          options={[...new Set([100, 500, 1_000, 2_000, 5_000, 10_000, settings.videoDailyCredits])].sort((a, b) => a - b).map((value) => ({ value, label: creditsLabel(value, undefined, words) }))} />
      </SettingsRow>
      <SettingsRow title={t("voice.mediaSettings.checkVideo")} description={t("voice.mediaSettings.checkVideoHint")}><TestButton run={() => voiceApi.testVideo().then((result) => t("voice.ui.clipsWork", { model: modelName(result.model) }))} /></SettingsRow>
    </SettingsGroup>
    {saveProblem && <p role="alert" className="text-xs text-danger">{t("voice.ui.saveFailed")}</p>}
  </div>;
}
