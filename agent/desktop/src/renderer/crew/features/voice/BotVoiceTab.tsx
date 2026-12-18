import { useRef, useState } from "react";
import { ImagePlus, LoaderCircle, Sparkles, Trash2 } from "lucide-react";
import { PLAYBACK_RATES, voiceLabel, type BotVoice } from "../../../../crew-media.js";
import type { CrewAvatar, CrewAvatarShape, CrewBot } from "../../../../shared.js";
import { AvatarCrop, SHAPES } from "../../avatars/AvatarCrop.js";
import { useModelName } from "../../../components/ModelPicker.js";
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

/** The bot's picture: generate one from a direction, upload one, or go back to its initial. */
function AvatarSection({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const [direction, setDirection] = useState("");
  const [busy, setBusy] = useState<"generating" | "uploading" | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const [cropping, setCropping] = useState<File | null>(null);
  const shape: CrewAvatarShape = bot.avatar.kind === "image" ? bot.avatar.shape ?? "circle" : "circle";
  const picture = (dataUrl: string, next: CrewAvatarShape): CrewAvatar => next === "circle" ? { kind: "image", dataUrl } : { kind: "image", dataUrl, shape: next };
  const done = async (job: () => Promise<string>, kind: "generating" | "uploading", next = shape) => {
    setBusy(kind); setProblem(null);
    try { await setAvatar(bot, picture(await job(), next)); await view.refresh(); }
    catch (error) { setProblem(problemText(error)); throw error; }
    finally { setBusy(null); }
  };
  return <section aria-label={t("voice.avatar.title")}>
    <h3>{t("voice.avatar.title")}</h3>
    <div className="flex items-center gap-3">
      <BotAvatar bot={bot} size={48} />
      <div className="crew-avatar-actions">
        <button type="button" className="button" disabled={!!busy} onClick={() => file.current?.click()}>{busy === "uploading" ? <LoaderCircle size={13} className="animate-spin" /> : <ImagePlus size={13} />}{t("voice.avatar.upload")}</button>
        {bot.avatar.kind === "image" && <button type="button" className="button" disabled={!!busy} onClick={() => void setAvatar(bot, { kind: "initial" }).then(() => view.refresh(), (error) => setProblem(problemText(error)))}><Trash2 size={13} />{t("common.remove")}</button>}
      </div>
      <input ref={file} type="file" hidden accept="image/png,image/jpeg,image/gif,image/webp" aria-label={t("voice.avatar.uploadLabel")}
        onChange={(event) => { const picked = event.target.files?.[0]; event.target.value = ""; if (picked && picked.size > 10 * 1024 * 1024) setProblem(t("voice.avatar.tooLarge")); else if (picked) setCropping(picked); }} />
    </div>
    {bot.avatar.kind === "image" && <div className="appearance-options mt-3" role="radiogroup" aria-label={t("voice.avatar.shape")}>
      {SHAPES.map((option) => <label key={option.value} className="appearance-choice">
        <input type="radio" name={`shape-${bot.id}`} checked={shape === option.value} onChange={() => { if (bot.avatar.kind === "image") void setAvatar(bot, picture(bot.avatar.dataUrl, option.value)).then(() => view.refresh(), (error) => setProblem(problemText(error))); }} />
        <span>{option.label}</span>
      </label>)}
    </div>}
    {cropping && <AvatarCrop file={cropping} shape={shape} close={() => setCropping(null)}
      save={async (png, next) => { await done(() => voiceApi.avatarFromImage(png), "uploading", next); setCropping(null); }} />}
    <form className="mt-3 flex gap-2" onSubmit={(event) => { event.preventDefault(); if (direction.trim()) void done(() => voiceApi.generateAvatar(bot.id, direction), "generating").catch(() => {}); }}>
      <input className="crew-input min-w-0 flex-1" aria-label={t("voice.avatar.describe")} placeholder={t("voice.avatar.describePlaceholder")} maxLength={500} value={direction} onChange={(event) => setDirection(event.target.value)} />
      <button type="submit" className="button" disabled={!!busy || !direction.trim()}>{busy === "generating" ? <LoaderCircle size={13} className="animate-spin" /> : <Sparkles size={13} />}{busy === "generating" ? t("voice.avatar.generating") : t("voice.avatar.generate")}</button>
    </form>
    {problem && <p role="alert" className="mt-2 text-xs text-danger">{problem}</p>}
  </section>;
}

function Row({ title, hint, children }: { title: string; hint?: string; children: React.ReactNode }) {
  return <div className="crew-voice-setting"><div className="min-w-0 flex-1"><div className="text-[13px]">{title}</div>{hint && <p className="text-xs text-muted">{hint}</p>}</div>{children}</div>;
}

/** A bot's Voice tab: its voice, how it speaks and its media models. */
export function BotVoiceTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const settings = useMediaSettings();
  const t = useT();
  const { catalog } = useMediaCatalog();
  const modelName = useModelName();
  const [problem, setProblem] = useState<string | null>(null);
  const own = botVoiceOf(bot);
  const save = (patch: Partial<BotVoice>) => { setProblem(null); void voiceApi.saveBotVoice(bot.id, patch).then(() => view.refresh(), (error) => setProblem(problemText(error))); };
  const followNote = own.everyReplyNote === null;
  const models = (listed: string[] | undefined, value: string | null, label: string, key: "imageModel" | "videoModel", appValue: string | null) =>
    <Choice label={label} value={value ?? ""} onChange={(next) => save({ [key]: next || null })}
      options={[{ value: "", label: appValue ? t("voice.bot.defaultModel", { model: modelName(appValue) }) : t("voice.bot.defaultAutomatic") }, ...(listed ?? []).map((id) => ({ value: id, label: modelName(id) })),
        ...(value && !(listed ?? []).includes(value) ? [{ value, label: t("voice.common.notAvailable", { model: modelName(value) }) }] : [])]} />;
  return <div className="crew-profile crew-voice-tab">
    <section aria-label={t("voice.bot.voiceOf", { name: bot.name })}>
      <h3>{t("voice.bot.voiceOf", { name: bot.name })}</h3>
      <p className="mb-2 text-xs text-muted">{own.voice ? t("voice.bot.ownVoice", { name: bot.name }) : settings.defaultVoice ? t("voice.bot.defaultVoice", { name: bot.name, voice: voiceLabel(settings.defaultVoice) }) : t("voice.bot.noVoice")}</p>
      <VoicePicker value={own.voice} name={bot.name} allowDefault defaultVoice={settings.defaultVoice} onChange={(voice) => save({ voice })} />
    </section>
    <section aria-label={t("voice.bot.speaking")}>
      <Row title={t("voice.bot.readAloud")} hint={t("voice.bot.readAloudHint")}><Switch label={t("voice.bot.readAloud")} checked={own.readAloud} onChange={(readAloud) => save({ readAloud })} /></Row>
      <Row title={t("voice.bot.voiceNotes")} hint={t("voice.bot.voiceNotesHint")}><Switch label={t("voice.bot.voiceNotes")} checked={own.voiceNotes} onChange={(voiceNotes) => save({ voiceNotes })} /></Row>
      <Row title={t("voice.bot.everyReply")} hint={followNote ? settings.everyReplyNote ? t("voice.bot.followOn") : t("voice.bot.followOff") : t("voice.bot.setHere")}>
        <span className="flex items-center gap-2">
          {!followNote && <button type="button" className="text-xs text-muted underline" onClick={() => save({ everyReplyNote: null })}>{t("voice.bot.useSetting")}</button>}
          <Switch label={t("voice.bot.everyReply")} disabled={!own.voiceNotes} checked={own.voiceNotes && (own.everyReplyNote ?? settings.everyReplyNote)} onChange={(everyReplyNote) => save({ everyReplyNote })} />
        </span>
      </Row>
      <Row title={t("voice.bot.speed")}>
        <Choice label={t("voice.bot.speed")} value={own.playbackRate ?? 0} onChange={(rate) => save({ playbackRate: rate === 0 ? null : rate })}
          options={[{ value: 0, label: t("voice.bot.defaultRate", { rate: rateLabel(settings.playbackRate) }) }, ...PLAYBACK_RATES.map((rate) => ({ value: rate, label: rateLabel(rate) }))]} />
      </Row>
      <Row title={t("voice.bot.notifications")} hint={t("voice.bot.notificationsHint")}><Switch label={t("voice.bot.notifications")} checked={own.notifications} onChange={(notifications) => save({ notifications })} /></Row>
    </section>
    <section aria-label={t("voice.bot.mediaModels")}>
      <h3>{t("voice.bot.media")}</h3>
      <Row title={t("voice.bot.imageModel")}>{models(catalog?.image, own.imageModel, t("voice.bot.imageModelFor"), "imageModel", settings.imageModel)}</Row>
      <Row title={t("voice.bot.videoModel")}>{models(catalog?.video, own.videoModel, t("voice.bot.videoModelFor"), "videoModel", settings.videoModel)}</Row>
    </section>
    <AvatarSection bot={bot} view={view} />
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
