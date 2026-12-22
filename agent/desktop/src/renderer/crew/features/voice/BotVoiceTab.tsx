import { useState } from "react";
import { PLAYBACK_RATES, voiceLabel, type BotVoice } from "../../../../crew-media.js";
import type { CrewBot } from "../../../../shared.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { SettingsRow } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { botVoiceOf, problemText, useMediaCatalog, useMediaSettings, voiceApi } from "./api.js";
import { Choice, rateLabel, Switch } from "./Settings.js";
import { VoicePicker } from "./VoicePicker.js";
import { useT } from "../../locales/use-locale.js";

/** A bot's Voice settings (on its Profile): its voice and how it speaks. The picture is edited on Profile's avatar only. */
export function BotVoiceTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const settings = useMediaSettings();
  const t = useT();
  const [problem, setProblem] = useState<string | null>(null);
  const own = botVoiceOf(bot);
  const save = (patch: Partial<BotVoice>) => { setProblem(null); void voiceApi.saveBotVoice(bot.id, patch).then(() => view.refresh(), (error) => { console.warn(`[voice] save: ${problemText(error)}`); setProblem(t("voice.ui.saveFailed")); }); };
  const followNote = own.everyReplyNote === null;
  return <div className="crew-profile crew-voice-tab">
    <section aria-label={t("voice.bot.speaking")}>
      <SettingsRow title={t("voice.ui.voice")} description={own.voice ? t("voice.bot.ownVoice", { name: bot.name })
        : settings.defaultVoice ? t("voice.bot.defaultVoice", { name: bot.name, voice: voiceLabel(settings.defaultVoice) }) : undefined}>
        <VoicePicker value={own.voice} name={bot.name} allowDefault defaultVoice={settings.defaultVoice} onChange={(voice) => save({ voice })} />
      </SettingsRow>
      <SettingsRow title={t("voice.bot.readAloud")} description={t("voice.bot.readAloudHint")}><Switch label={t("voice.bot.readAloud")} checked={own.readAloud} onChange={(readAloud) => save({ readAloud })} /></SettingsRow>
      <SettingsRow title={t("voice.bot.voiceNotes")} description={t("voice.bot.voiceNotesHint")}><Switch label={t("voice.bot.voiceNotes")} checked={own.voiceNotes} onChange={(voiceNotes) => save({ voiceNotes })} /></SettingsRow>
      <SettingsRow title={t("voice.bot.everyReply")} description={followNote ? settings.everyReplyNote ? t("voice.bot.followOn") : t("voice.bot.followOff") : t("voice.bot.setHere")}>
        <span className="flex items-center gap-2">
          {!followNote && <button type="button" className="crew-voice-link" onClick={() => save({ everyReplyNote: null })}>{t("voice.bot.useSetting")}</button>}
          <Switch label={t("voice.bot.everyReply")} disabled={!own.voiceNotes} checked={own.voiceNotes && (own.everyReplyNote ?? settings.everyReplyNote)} onChange={(everyReplyNote) => save({ everyReplyNote })} />
        </span>
      </SettingsRow>
      <SettingsRow title={t("voice.bot.speed")}>
        <Choice label={t("voice.bot.speed")} value={own.playbackRate ?? 0} onChange={(rate) => save({ playbackRate: rate === 0 ? null : rate })}
          options={[{ value: 0, label: rateLabel(settings.playbackRate) }, ...PLAYBACK_RATES.filter((rate) => rate !== settings.playbackRate).map((rate) => ({ value: rate, label: rateLabel(rate) }))]} />
      </SettingsRow>
      <SettingsRow title={t("voice.bot.notifications")} description={t("voice.bot.notificationsHint")}><Switch label={t("voice.bot.notifications")} checked={own.notifications} onChange={(notifications) => save({ notifications })} /></SettingsRow>
    </section>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}

/** A bot's picture and video models, on its Abilities page: each follows the app's choice until set here. */
export function BotMediaModels({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const settings = useMediaSettings();
  const t = useT();
  const { catalog } = useMediaCatalog();
  const modelName = useModelName();
  const [problem, setProblem] = useState<string | null>(null);
  const own = botVoiceOf(bot);
  const save = (patch: Partial<BotVoice>) => { setProblem(null); void voiceApi.saveBotVoice(bot.id, patch).then(() => view.refresh(), (error) => { console.warn(`[voice] save: ${problemText(error)}`); setProblem(t("voice.ui.saveFailed")); }); };
  const models = (listed: string[] | undefined, value: string | null, label: string, key: "imageModel" | "videoModel", appValue: string | null) =>
    <Choice label={label} value={value ?? ""} onChange={(next) => save({ [key]: next || null })}
      options={[{ value: "", label: appValue ? modelName(appValue) : t("voice.common.automatic") }, ...(listed ?? []).filter((id) => id !== appValue).map((id) => ({ value: id, label: modelName(id) })),
        ...(value && !(listed ?? []).includes(value) ? [{ value, label: t("voice.common.notAvailable", { model: modelName(value) }) }] : [])]} />;
  return <div className="crew-profile crew-voice-tab">
    <SettingsRow title={t("voice.bot.imageModel")}>{models(catalog?.image, own.imageModel, t("voice.bot.imageModelFor"), "imageModel", settings.imageModel)}</SettingsRow>
    <SettingsRow title={t("voice.bot.videoModel")}>{models(catalog?.video, own.videoModel, t("voice.bot.videoModelFor"), "videoModel", settings.videoModel)}</SettingsRow>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
