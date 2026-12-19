import { Globe } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { Button } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { PageCards } from "./Cards.js";
import { browserApi, usePanelTarget } from "./state.js";

/** One bot's browser requests: its ask to hand over, and the page's own questions, above the message box. */
function BotBrowserDock({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const { state } = usePanelTarget(bot.id, view.roster);
  if (!state) return null;
  const request = state.control.request;
  const holds = state.control.state === "user";
  const report = (error: Error) => view.report(error.message);
  return <>
    {request && <section className="ui-approval screen-dock" role="alert" aria-label={t("computer.dock.needsYou", { name: request.botName })}>
      <div className="ui-approval-head">
        <span className="ui-approval-mark" aria-hidden="true"><Globe size={16} /></span>
        <h2>{t("computer.dock.needsYou", { name: request.botName })}</h2>
      </div>
      <p className="ui-approval-line">{request.reason}</p>
      <div className="ui-approval-actions">
        <span className="ui-approval-spacer" />
        {holds ? <Button size="sm" variant="primary" onClick={() => void browserApi.handBack(bot.id).catch(report)}>{t("browser.doneHandBack")}</Button> : <>
          <Button size="sm" onClick={() => void browserApi.declineRequest(bot.id, request.id).catch(report)}>{t("browser.notNow")}</Button>
          <Button size="sm" variant="primary" onClick={() => void browserApi.take(bot.id).catch(report)}>{t("browser.takeControl")}</Button>
        </>}
      </div>
    </section>}
    <PageCards botId={bot.id} cards={state.cards} show="asks" docked />
  </>;
}

/** Above a bot chat's message box: everything its browser needs from the person, in one place. */
export function BrowserDock({ view }: { view: CrewView }) {
  if (!view.bot || view.channel) return null;
  return <BotBrowserDock key={view.bot.id} bot={view.bot} view={view} />;
}
