import { LoaderCircle, Pause, Play, Square, Volume2 } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import { IconButton } from "../../../ui/index.js";
import { requestChat } from "../../chat/commands-bus.js";
import { t, useT } from "../../locales/use-locale.js";
import { messageMenuItems } from "../../slots/message-menu.js";
import { botVoiceOf, currentSettings, loadSettings } from "./api.js";
import { speaker, useSpeaker } from "./speaker.js";

/** Starts reading one reply aloud in its bot's voice, or says where to pick a voice. */
export async function readAloud(id: string, text: string, bot: CrewBot | undefined): Promise<void> {
  await loadSettings();
  const settings = currentSettings();
  const own = botVoiceOf(bot);
  if (!(own.voice ?? settings.defaultVoice)) {
    requestChat({ type: "toast", text: bot ? t("voice.speak.pickVoiceFor", { name: bot.name }) : t("voice.speak.pickVoice") });
    return;
  }
  void speaker.speak(id, text, { ...(bot ? { botId: bot.id } : {}), rate: own.playbackRate ?? settings.playbackRate });
}

// Read aloud lives in the reply's "..." menu with the other message actions.
messageMenuItems.register({
  id: "voice-read-aloud", order: 20, appliesTo: ["bot"], icon: <Volume2 size={15} />,
  label: () => t("voice.speak.read"),
  hidden: (props) => !props.text.trim() || props.running,
  run: (props) => readAloud(`read-${props.turn.id}`, props.text, props.speaker),
});

/** While one reply is read aloud: pause or resume, and stop, under that reply only. */
export function SpeakButton({ id }: { id: string }) {
  const t = useT();
  const snapshot = useSpeaker();
  if (snapshot.key !== id) return snapshot.failed === id && snapshot.problem ? <span role="alert" className="text-xs text-muted">{snapshot.problem}</span> : null;
  if (snapshot.state === "idle") return null;
  return <span className="crew-speak" data-state={snapshot.state}>
    {snapshot.state === "preparing" ? <span className="crew-speak-wait" role="status" aria-label={t("voice.speak.preparing")}><LoaderCircle size={14} className="animate-spin" /></span>
      : snapshot.state === "paused" ? <IconButton label={t("voice.speak.resume")} icon={<Play size={14} />} onClick={() => speaker.resume()} />
        : <IconButton label={t("voice.speak.pause")} icon={<Pause size={14} />} onClick={() => speaker.pause()} />}
    <IconButton label={t("voice.speak.stop")} icon={<Square size={12} className="fill-current" />} onClick={() => speaker.stop()} />
  </span>;
}
