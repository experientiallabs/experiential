import type { CrewBot } from "../../../../shared.js";
import { BotAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import { placeOf } from "../../screen/ScreenTab.js";
import { useComputer, useFrames, useFrameUrl } from "../../screen/state.js";
import { openProfileTab } from "../../slots/profile-tabs.js";

/**
 * N-1019: the bot's computer, read from the computer-use feature: Working while one of its screen
 * actions runs or waits, else Asleep; the latest picture it took (or its sleeping avatar). A click
 * opens the Screen tab. Shown only when computer use is on and the bot has a computer.
 */
export function ComputerCard({ bot }: { bot: CrewBot }) {
  const t = useT();
  const { overview } = useComputer();
  const frames = useFrames(bot.conversationId);
  const latest = frames.findLast((frame) => frame.botId === bot.id) ?? null;
  const url = useFrameUrl(bot.conversationId, latest?.id ?? null);
  if (!overview?.settings.enabled || placeOf(bot) === "off") return null;
  const control = overview.control;
  const working = control.busy?.botId === bot.id || control.waiting.some((entry) => entry.botId === bot.id);
  return <section aria-label={t("rosterCross.computer")}>
    <h3>{t("rosterCross.computer")}</h3>
    <ul className="crew-bp-list"><li>
      <button type="button" className="crew-bp-row" onClick={() => openProfileTab("screen")}>
        <span className="crew-bp-computer-thumb">{url ? <img src={url} alt="" /> : <BotAvatar bot={{ ...bot, paused: true }} size={28} />}</span>
        <span className="crew-bp-row-title">{t("rosterCross.computerOf", { name: bot.name })}</span>
        <span className="crew-bp-row-meta">{working ? t("rosterCross.working") : t("rosterCross.asleep")}</span>
      </button>
    </li></ul>
  </section>;
}
