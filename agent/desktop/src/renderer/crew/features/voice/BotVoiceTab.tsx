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

/** Saves a bot's picture through the roster, so it shows everywhere the bot does. */
async function setAvatar(bot: CrewBot, avatar: CrewAvatar): Promise<void> {
  await window.desktop.crew.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model: bot.model, color: bot.color, avatar });
}

/** The bot's picture: generate one from a direction, upload one, or go back to its initial. */
function AvatarSection({ bot, view }: { bot: CrewBot; view: CrewView }) {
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
  return <section aria-label="Picture">
    <h3>Picture</h3>
    <div className="flex items-center gap-3">
      <BotAvatar bot={bot} size={48} />
      <div className="crew-avatar-actions">
        <button type="button" className="button" disabled={!!busy} onClick={() => file.current?.click()}>{busy === "uploading" ? <LoaderCircle size={13} className="animate-spin" /> : <ImagePlus size={13} />}Upload</button>
        {bot.avatar.kind === "image" && <button type="button" className="button" disabled={!!busy} onClick={() => void setAvatar(bot, { kind: "initial" }).then(() => view.refresh(), (error) => setProblem(problemText(error)))}><Trash2 size={13} />Remove</button>}
      </div>
      <input ref={file} type="file" hidden accept="image/png,image/jpeg,image/gif,image/webp" aria-label="Upload a picture"
        onChange={(event) => { const picked = event.target.files?.[0]; event.target.value = ""; if (picked && picked.size > 10 * 1024 * 1024) setProblem("Pick a picture smaller than 10 MB."); else if (picked) setCropping(picked); }} />
    </div>
    {bot.avatar.kind === "image" && <div className="appearance-options mt-3" role="radiogroup" aria-label="Picture shape">
      {SHAPES.map((option) => <label key={option.value} className="appearance-choice">
        <input type="radio" name={`shape-${bot.id}`} checked={shape === option.value} onChange={() => { if (bot.avatar.kind === "image") void setAvatar(bot, picture(bot.avatar.dataUrl, option.value)).then(() => view.refresh(), (error) => setProblem(problemText(error))); }} />
        <span>{option.label}</span>
      </label>)}
    </div>}
    {cropping && <AvatarCrop file={cropping} shape={shape} close={() => setCropping(null)}
      save={async (png, next) => { await done(() => voiceApi.avatarFromImage(png), "uploading", next); setCropping(null); }} />}
    <form className="mt-3 flex gap-2" onSubmit={(event) => { event.preventDefault(); if (direction.trim()) void done(() => voiceApi.generateAvatar(bot.id, direction), "generating").catch(() => {}); }}>
      <input className="crew-input min-w-0 flex-1" aria-label="Describe the picture" placeholder="Describe a picture, e.g. a calm fox in a scarf" maxLength={500} value={direction} onChange={(event) => setDirection(event.target.value)} />
      <button type="submit" className="button" disabled={!!busy || !direction.trim()}>{busy === "generating" ? <LoaderCircle size={13} className="animate-spin" /> : <Sparkles size={13} />}{busy === "generating" ? "Generating" : "Generate"}</button>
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
  const { catalog } = useMediaCatalog();
  const modelName = useModelName();
  const [problem, setProblem] = useState<string | null>(null);
  const own = botVoiceOf(bot);
  const save = (patch: Partial<BotVoice>) => { setProblem(null); void voiceApi.saveBotVoice(bot.id, patch).then(() => view.refresh(), (error) => setProblem(problemText(error))); };
  const followNote = own.everyReplyNote === null;
  const models = (listed: string[] | undefined, value: string | null, label: string, key: "imageModel" | "videoModel", appValue: string | null) =>
    <Choice label={label} value={value ?? ""} onChange={(next) => save({ [key]: next || null })}
      options={[{ value: "", label: `Default (${appValue ? modelName(appValue) : "automatic"})` }, ...(listed ?? []).map((id) => ({ value: id, label: modelName(id) })),
        ...(value && !(listed ?? []).includes(value) ? [{ value, label: `${modelName(value)} (not available)` }] : [])]} />;
  return <div className="crew-profile crew-voice-tab">
    <section aria-label={`${bot.name}'s voice`}>
      <h3>{bot.name}'s voice</h3>
      <p className="mb-2 text-xs text-muted">{own.voice ? `${bot.name} speaks in its own voice.` : settings.defaultVoice ? `${bot.name} speaks in your default voice, ${voiceLabel(settings.defaultVoice)}. Pick another to give it its own.` : "No voice yet. Pick one to hear replies and call this bot."}</p>
      <VoicePicker value={own.voice} name={bot.name} allowDefault defaultVoice={settings.defaultVoice} onChange={(voice) => save({ voice })} />
    </section>
    <section aria-label="Speaking">
      <Row title="Read replies aloud" hint="Speaks its answers as they arrive, even from another chat."><Switch label="Read replies aloud" checked={own.readAloud} onChange={(readAloud) => save({ readAloud })} /></Row>
      <Row title="Voice notes" hint="Lets it send spoken notes."><Switch label="Voice notes" checked={own.voiceNotes} onChange={(voiceNotes) => save({ voiceNotes })} /></Row>
      <Row title="Voice note with every reply" hint={followNote ? `Uses your Voice setting (${settings.everyReplyNote ? "on" : "off"}).` : "Set for this bot."}>
        <span className="flex items-center gap-2">
          {!followNote && <button type="button" className="text-xs text-muted underline" onClick={() => save({ everyReplyNote: null })}>Use your setting</button>}
          <Switch label="Voice note with every reply" disabled={!own.voiceNotes} checked={own.voiceNotes && (own.everyReplyNote ?? settings.everyReplyNote)} onChange={(everyReplyNote) => save({ everyReplyNote })} />
        </span>
      </Row>
      <Row title="Playback speed">
        <Choice label="Playback speed" value={own.playbackRate ?? 0} onChange={(rate) => save({ playbackRate: rate === 0 ? null : rate })}
          options={[{ value: 0, label: `Default (${rateLabel(settings.playbackRate)})` }, ...PLAYBACK_RATES.map((rate) => ({ value: rate, label: rateLabel(rate) }))]} />
      </Row>
      <Row title="Notifications" hint="A desktop notice when it finishes while the app is in the background."><Switch label="Notifications" checked={own.notifications} onChange={(notifications) => save({ notifications })} /></Row>
    </section>
    <section aria-label="Media models">
      <h3>Media</h3>
      <Row title="Image model">{models(catalog?.image, own.imageModel, "Image model for this bot", "imageModel", settings.imageModel)}</Row>
      <Row title="Video model">{models(catalog?.video, own.videoModel, "Video model for this bot", "videoModel", settings.videoModel)}</Row>
    </section>
    <AvatarSection bot={bot} view={view} />
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
