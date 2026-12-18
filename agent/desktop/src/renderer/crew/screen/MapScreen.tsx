import type { CrewBot } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { placeOf } from "./ScreenTab.js";
import { useFrames, useFrameUrl } from "./state.js";

/**
 * A bot's screen on its Team map card: the latest picture it took, whether it works now, and its
 * last step's caption. Only for bots with a computer.
 */
export function MapScreen({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const place = placeOf(bot);
  const frames = useFrames(place === "off" ? null : bot.conversationId);
  const latest = frames.at(-1) ?? null;
  const url = useFrameUrl(bot.conversationId, latest?.id ?? null);
  if (place === "off") return null;
  const working = view.activity({ kind: "bot", id: bot.id }).working;
  return <div className="map-screen" aria-label={t("screen.map.label", { name: bot.name })}>
    <div className="map-screen-picture">{url ? <img src={url} alt="" /> : <span>{t("screen.map.empty")}</span>}</div>
    <div className="map-screen-line">
      <span className="map-screen-state" data-working={working || undefined}>{t(working ? "screen.map.working" : "screen.map.idle")}</span>
      {latest && <span className="min-w-0 flex-1 truncate text-muted" title={latest.caption}>{latest.caption}</span>}
    </div>
  </div>;
}
