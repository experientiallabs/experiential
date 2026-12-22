import { IconButton } from "../../../ui/index.js";
import { Plus } from "lucide-react";
import type { CrewBot, CrewChat } from "../../../../shared.js";
import { formatInstant } from "../../../../main/crew/automations/schedule.js";
import { problemText, sameChat, localTriggerPhrase } from "../../automations/logic.js";
import { act, api, openPage, useAutomations } from "../../automations/store.js";
import { Switch } from "../../automations/ui.js";
import { botThreads } from "../../bot-panel/model.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";

/** How many automations the card lists before "Show more" opens the page. */
export const CARD_AUTOMATIONS = 3;

/**
 * N-1016, N-1017: the bot's automations (the routines of the automations feature): up to three,
 * each with its trigger, a failure streak and its switch; a click or + opens the editor locked to
 * this bot.
 */
export function AutomationsCard({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const { snapshot, error, reload } = useAutomations();
  const chat: CrewChat = { kind: "bot", id: bot.id };
  const mine = snapshot?.automations.filter((entry) => sameChat(entry.chat, chat)) ?? [];
  const shown = mine.slice(0, CARD_AUTOMATIONS);
  const editor = (id: string | null) => openPage({ filter: chat, panel: id, editing: { kind: "editor", id, preset: { chat } } });
  const readOnly = !!snapshot?.problem;
  // Unnamed on purpose: the Automations page and profile tab already own a region of that name.
  return <section className="crew-bp-automations">
    <div className="crew-bp-heading"><h3>{t("rosterCross.automations")}</h3>
      {/* The count, and the run log of this bot's automations (the page's Runs view, filtered to it). */}
      {mine.length > 0 && <span className="crew-bp-row-meta crew-bp-count" aria-label={t("roster.automations.count", { count: mine.length })}>{mine.length}</span>}
      {mine.length > 0 && <button type="button" className="crew-bp-link ms-auto" onClick={() => openPage({ filter: chat, view: "runs", panel: null, editing: null })}>{t("automations.page.runs")}</button>}
      <IconButton size={24} label={t("rosterCross.newAutomation")} title={t("rosterCross.newAutomation")} disabled={readOnly || !snapshot}
        icon={<Plus size={14} />} onClick={() => editor(null)} /></div>
    {error && !snapshot ? <p role="alert" className="crew-bp-empty" data-tone="danger">{t("rosterCross.loadError", { problem: error })}{" "}
      <button type="button" className="crew-bp-link" onClick={() => void reload()}>{t("rosterCross.tryAgain")}</button></p>
      : snapshot?.problem ? <p role="alert" className="crew-bp-empty" data-tone="danger">{snapshot.problem}</p>
      : !snapshot ? null
      // One way to add: the heading's +; the empty line only says so.
      : !mine.length ? <p className="crew-bp-empty">{t("rosterCross.noAutomations")}</p>
      : <ul className="crew-bp-list">{shown.map((entry) => {
        const finished = entry.schedule?.kind === "once" && !entry.enabled && !!entry.lastRun;
        return <li key={entry.id} className="crew-bp-card-row">
          <button type="button" className="crew-bp-row" onClick={() => editor(entry.id)}>
            <span className="crew-bp-card-copy">
              <span className="crew-bp-row-title">{entry.name} <span className="text-muted">· {localTriggerPhrase(entry, snapshot.timeZone, snapshot.now)}</span></span>
              {entry.failures > 0 && <span className="crew-bp-row-meta" data-tone="danger">{t("rosterCross.failures", { count: entry.failures })}</span>}
            </span>
          </button>
          {finished ? <span className="crew-bp-row-meta">{t("rosterCross.finished")}</span>
            : <Switch checked={entry.enabled} label={entry.name} disabled={readOnly}
              onChange={(on) => void act(() => api.setEnabled(entry.id, on)).catch((failure) => view.report(problemText(failure)))} />}
        </li>;
      })}</ul>}
    {mine.length > CARD_AUTOMATIONS && <button type="button" className="crew-bp-link crew-bp-more" onClick={() => openPage({ filter: chat, panel: null, view: "list" })}>{t("rosterCross.showMore")}</button>}
  </section>;
}

/**
 * N-1018: what is waiting to happen for this bot: its check-backs and its waits, each with the
 * conversation it returns to; a click opens that conversation. Hidden when there is nothing.
 */
export function PendingCard({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const { snapshot, error, reload } = useAutomations();
  if (error && !snapshot) return <section aria-label={t("rosterCross.pending")}>
    <h3>{t("rosterCross.pending")}</h3>
    <p role="alert" className="crew-bp-empty" data-tone="danger">{t("rosterCross.loadError", { problem: error })}{" "}
      <button type="button" className="crew-bp-link" onClick={() => void reload()}>{t("rosterCross.tryAgain")}</button></p>
  </section>;
  const waits = snapshot?.waits.filter((wait) => wait.botId === bot.id) ?? [];
  if (!snapshot || !waits.length) return null;
  const { open } = botThreads(bot, view.state.conversations);
  const titleOf = (chat: CrewChat) => open.find((row) => row.conversationId === (chat.kind === "bot" && chat.thread ? chat.thread : bot.conversationId))?.title
    ?? (chat.kind === "channel" ? view.roster.channels.find((channel) => channel.id === chat.id)?.name : undefined);
  const when = (at: number) => formatInstant(at, snapshot.timeZone, snapshot.now);
  return <section aria-label={t("rosterCross.pending")}>
    <h3>{t("rosterCross.pending")}</h3>
    <ul className="crew-bp-list">{waits.map((wait) => <li key={wait.id}>
      <button type="button" className="crew-bp-row crew-bp-card-row-button" onClick={() => view.select(wait.chat)}>
        <span className="crew-bp-card-copy">
          <span className="crew-bp-row-title">{wait.condition.kind === "time" ? t("rosterCross.checkBack", { when: when(wait.condition.at) }) : t("rosterCross.waitUntil", { when: when(wait.endsAt) })}</span>
          <span className="crew-bp-row-meta">{titleOf(wait.chat) ?? wait.label}</span>
        </span>
      </button>
    </li>)}</ul>
  </section>;
}
