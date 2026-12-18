import type { CrewBot, Turn } from "../../../../shared.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { useT } from "../../locales/use-locale.js";

/**
 * Under a reply that went to another model because the message carried pictures the bot's own
 * model cannot see (the voice feature's picture route).
 */
export function PictureModelNote({ turn, speaker }: { turn: Turn; speaker?: CrewBot }) {
  const modelName = useModelName();
  const t = useT();
  const start = turn.events.find((event) => event.type === "run_start");
  if (!speaker || !start || start.type !== "run_start" || !start.model || start.model === speaker.model) return null;
  return <p className="crew-media-notice">{t("voice.pictureRoute", { name: speaker.name, model: modelName(start.model) })}</p>;
}
