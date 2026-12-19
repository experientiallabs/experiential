import { useRef, useState } from "react";
import { ImagePlus, LoaderCircle, Sparkles, Trash2 } from "lucide-react";
import { PLAYBACK_RATES, type BotVoice } from "../../../../crew-media.js";
import type { CrewAvatar, CrewBot } from "../../../../shared.js";
import { AvatarCrop } from "../../avatars/AvatarCrop.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { Button, SettingsRow } from "../../../ui/index.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { botVoiceOf, problemText, useMediaCatalog, useMediaSettings, voiceApi } from "./api.js";
import { Choice, rateLabel, Switch } from "./Settings.js";
import { VoicePicker } from "./VoicePicker.js";
import { useT } from "../../locales/use-locale.js";

/** Saves a bot's picture through the roster, so it shows everywhere the bot does. */
async function setAvatar(bot: CrewBot, avatar: CrewAvatar): Promise<void> {
  await window.desktop.crew.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model: bot.model, color: bot.color, avatar });
}

/** The bot's picture (always a circle): generate one from a direction, upload one, or go back to its initial. */
function AvatarSection({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const [direction, setDirection] = useState("");
  const [busy, setBusy] = useState<"generating" | "uploading" | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const [cropping, setCropping] = useState<File | null>(null);
  const fail = (error: unknown) => { console.warn(`[voice] avatar: ${problemText(error)}`); setProblem(t("voice.ui.avatarFailed")); };
  const done = async (job: () => Promise<string>, kind: "generating" | "uploading") => {
    setBusy(kind); setProblem(null);
    try { await setAvatar(bot, { kind: "image", dataUrl: await job() }); await view.refresh(); }
    catch (error) { fail(error); throw error; }
    finally { setBusy(null); }
  };
  return <section aria-label={t("voice.avatar.title")}>
    <h3>{t("voice.avatar.title")}</h3>
    <div className="flex items-center gap-3">
      <BotAvatar bot={bot} size={36} />
      <div className="crew-avatar-actions">
        <Button size="sm" disabled={!!busy} icon={busy === "uploading" ? <LoaderCircle size={14} className="animate-spin" /> : <ImagePlus size={14} />} onClick={() => file.current?.click()}>{t("voice.avatar.upload")}</Button>
        {bot.avatar.kind === "image" && <Button size="sm" disabled={!!busy} icon={<Trash2 size={14} />} onClick={() => void setAvatar(bot, { kind: "initial" }).then(() => view.refresh(), fail)}>{t("common.remove")}</Button>}
      </div>
      <input ref={file} type="file" hidden accept="image/png,image/jpeg,image/gif,image/webp" aria-label={t("voice.avatar.uploadLabel")}
        onChange={(event) => { const picked = event.target.files?.[0]; event.target.value = ""; if (picked && picked.size > 10 * 1024 * 1024) setProblem(t("voice.avatar.tooLarge")); else if (picked) setCropping(picked); }} />
    </div>
    {cropping && <AvatarCrop file={cropping} close={() => setCropping(null)}
      save={async (png) => { await done(() => voiceApi.avatarFromImage(png), "uploading"); setCropping(null); }} />}
    <form className="mt-3 flex gap-2" onSubmit={(event) => { event.preventDefault(); if (direction.trim()) void done(() => voiceApi.generateAvatar(bot.id, direction), "generating").catch(() => {}); }}>
      <input className="crew-input min-w-0 flex-1" aria-label={t("voice.avatar.describe")} placeholder={t("voice.avatar.describePlaceholder")} maxLength={500} value={direction} onChange={(event) => setDirection(event.target.value)} />
      <Button size="sm" type="submit" disabled={!!busy || !direction.trim()} icon={busy === "generating" ? <LoaderCircle size={14} className="animate-spin" /> : <Sparkles size={14} />}>
        {busy === "generating" ? t("voice.avatar.generating") : t("voice.avatar.generate")}</Button>
    </form>
    {problem && <p role="alert" className="mt-2 text-xs text-danger">{problem}</p>}
  </section>;
}

/** A bot's Voice tab: its voice, how it speaks and its media models. */
export function BotVoiceTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const settings = useMediaSettings();
  const t = useT();
  const { catalog } = useMediaCatalog();
  const modelName = useModelName();
  const [problem, setProblem] = useState<string | null>(null);
  const own = botVoiceOf(bot);
  const save = (patch: Partial<BotVoice>) => { setProblem(null); void voiceApi.saveBotVoice(bot.id, patch).then(() => view.refresh(), (error) => { console.warn(`[voice] save: ${problemText(error)}`); setProblem(t("voice.ui.saveFailed")); }); };
  const followNote = own.everyReplyNote === null;
  const models = (listed: string[] | undefined, value: string | null, label: string, key: "imageModel" | "videoModel", appValue: string | null) =>
    <Choice label={label} value={value ?? ""} onChange={(next) => save({ [key]: next || null })}
      options={[{ value: "", label: appValue ? modelName(appValue) : t("voice.common.automatic") }, ...(listed ?? []).filter((id) => id !== appValue).map((id) => ({ value: id, label: modelName(id) })),
        ...(value && !(listed ?? []).includes(value) ? [{ value, label: t("voice.common.notAvailable", { model: modelName(value) }) }] : [])]} />;
  return <div className="crew-profile crew-voice-tab">
    <section aria-label={t("voice.bot.speaking")}>
      <SettingsRow title={t("voice.ui.voice")}>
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
    <section aria-label={t("voice.bot.mediaModels")}>
      <h3>{t("voice.bot.media")}</h3>
      <SettingsRow title={t("voice.bot.imageModel")}>{models(catalog?.image, own.imageModel, t("voice.bot.imageModelFor"), "imageModel", settings.imageModel)}</SettingsRow>
      <SettingsRow title={t("voice.bot.videoModel")}>{models(catalog?.video, own.videoModel, t("voice.bot.videoModelFor"), "videoModel", settings.videoModel)}</SettingsRow>
    </section>
    <AvatarSection bot={bot} view={view} />
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
