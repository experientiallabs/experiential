import { LoaderCircle, Pause, Play, Square, Volume2 } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import { botVoiceOf, useMediaSettings } from "./api.js";
import { speaker, useSpeaker } from "./speaker.js";
import { useT } from "../../locales/use-locale.js";

/** Read aloud on one reply: read, pause, resume, stop. */
export function SpeakButton({ id, text, bot }: { id: string; text: string; bot: CrewBot | undefined }) {
  const settings = useMediaSettings();
  const t = useT();
  const snapshot = useSpeaker();
  const mine = snapshot.key === id;
  const own = botVoiceOf(bot);
  const voice = own.voice ?? settings.defaultVoice;
  const rate = own.playbackRate ?? settings.playbackRate;
  if (!text.trim()) return null;
  const unavailable = !voice ? bot ? t("voice.speak.pickVoiceFor", { name: bot.name }) : t("voice.speak.pickVoice") : null;
  const read = () => void speaker.speak(id, text, { ...(bot ? { botId: bot.id } : {}), rate });
  return <span className="crew-speak" data-state={mine ? snapshot.state : "idle"}>
    {!mine || snapshot.state === "idle"
      ? <button type="button" className="crew-footer-button" aria-label={t("voice.speak.read")} title={unavailable ?? t("voice.speak.read")} disabled={!!unavailable} onClick={read}><Volume2 size={14} /></button>
      : <>
        {snapshot.state === "preparing" ? <span className="crew-footer-button" role="status" aria-label={t("voice.speak.preparing")}><LoaderCircle size={14} className="animate-spin" /></span>
          : snapshot.state === "paused" ? <button type="button" className="crew-footer-button" aria-label={t("voice.speak.resume")} onClick={() => speaker.resume()}><Play size={14} /></button>
            : <button type="button" className="crew-footer-button" aria-label={t("voice.speak.pause")} onClick={() => speaker.pause()}><Pause size={14} /></button>}
        <button type="button" className="crew-footer-button" aria-label={t("voice.speak.stop")} onClick={() => speaker.stop()}><Square size={12} /></button>
      </>}
    {snapshot.failed === id && snapshot.problem && <span role="alert" className="text-xs text-danger">{snapshot.problem}</span>}
  </span>;
}
