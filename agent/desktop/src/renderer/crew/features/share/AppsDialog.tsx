import { Fragment, useState } from "react";
import { ConnectorMark, useConnectors } from "../../../components/Connectors.js";
import type { CrewBot } from "../../../../shared.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { messageOf, Problem, ShareDialog } from "./ShareDialog.js";
import { openConnectorSettings } from "./store.js";
import { SavedAppsSection } from "../localapps/SavedApps.js";
import { useT } from "../../locales/use-locale.js";

/**
 * The connector directory from the bots' side: each connected app and which bots may use it,
 * changed in one place. A bot's own profile has the same switches.
 */
export function AppsDialog({ view, focus, close }: { view: CrewView; focus?: string; close: () => void }) {
  const t = useT();
  const { rows, problem: loadProblem } = useConnectors();
  const [open, setOpen] = useState<string | null>(focus ?? null);
  const [problem, setProblem] = useState("");
  // Choices made here show at once; the app state catches up after the save.
  const [made, setMade] = useState<Record<string, string[]>>({});
  // Choices are per account (`<connector>/<connection>`), so a bot can use one account of an app and not another.
  const keyOf = (entry: { id: string; connectionId: string }) => `${entry.id}/${entry.connectionId}`;
  const chosen = (bot: CrewBot) => made[bot.id] ?? view.state.conversations.find((conversation) => conversation.id === bot.conversationId)?.connectors?.map(keyOf) ?? [];
  const accountKeys = (row: (typeof rows)[number]) => (row.accounts ?? []).filter((account) => !account.signedOut).map((account) => keyOf({ id: row.id, connectionId: account.connectionId }));
  const uses = (bot: CrewBot, keys: string[]) => keys.some((key) => chosen(bot).includes(key));
  const connected = rows.filter((row) => row.connectionId);
  const others = rows.filter((row) => !row.connectionId);
  async function toggle(bot: CrewBot, keys: string[], on: boolean) {
    setProblem("");
    const before = chosen(bot);
    const next = on ? [...before.filter((entry) => !keys.includes(entry)), ...keys] : before.filter((entry) => !keys.includes(entry));
    setMade((current) => ({ ...current, [bot.id]: next }));
    try { const saved = await window.desktop.crew.setConnectors(bot.id, next); setMade((current) => ({ ...current, [bot.id]: saved.connectors?.map(keyOf) ?? [] })); await view.refresh(); }
    catch (error) { setMade((current) => ({ ...current, [bot.id]: before })); setProblem(messageOf(error)); }
  }
  return <ShareDialog title={t("sharing.apps.title")} close={close} footer={<button type="button" className="button" onClick={() => openConnectorSettings()}>{t("sharing.apps.connectApp")}</button>}>
    <SavedAppsSection view={view} />
    <section aria-label={t("sharing.apps.connectedLabel")} className="flex flex-col gap-1">
      <h3>{t("sharing.apps.connected")}</h3>
      {!connected.length && <p className="text-xs leading-5 text-muted">{t("sharing.apps.none")}</p>}
      <div className="share-list">
        {connected.map((row) => {
          const keys = accountKeys(row);
          const users = view.roster.bots.filter((bot) => uses(bot, keys));
          const several = (row.accounts ?? []).filter((account) => !account.signedOut);
          const expanded = open === row.id;
          return <div key={row.id} className="flex flex-col">
            <div className="share-row items-center">
              <ConnectorMark id={row.id} name={row.name} />
              <span className="share-row-copy"><strong>{row.name}</strong>
                <span>{[several.length > 1 ? t("sharing.apps.accounts", { count: several.length }) : row.label, users.length ? t("sharing.apps.usedBy", { names: users.map((bot) => bot.name).join(", ") }) : t("sharing.apps.unused")].filter(Boolean).join(" · ")}</span></span>
              <button type="button" className="button" aria-expanded={expanded} aria-label={t("sharing.apps.whichBots", { name: row.name })} onClick={() => setOpen(expanded ? null : row.id)}>{expanded ? t("sharing.done") : t("sharing.apps.change")}</button>
            </div>
            {expanded && <div className="crew-members mb-2" role="group" aria-label={t("sharing.apps.botsThatCan", { name: row.name })}>
              {view.roster.bots.map((bot) => <Fragment key={bot.id}>
                <label>
                  <input type="checkbox" checked={uses(bot, keys)} onChange={(event) => void toggle(bot, keys, event.target.checked)} />
                  <BotAvatar bot={bot} size={24} /><span className="text-[13px]">{bot.name}</span>
                </label>
                {several.length > 1 && uses(bot, keys) && several.map((account) => <label key={account.connectionId} className="crew-connector-account">
                  <input type="checkbox" checked={chosen(bot).includes(keyOf({ id: row.id, connectionId: account.connectionId }))} aria-label={t("sharing.apps.botCanUse", { bot: bot.name, account: account.label })}
                    onChange={(event) => void toggle(bot, [keyOf({ id: row.id, connectionId: account.connectionId })], event.target.checked)} /><span className="text-[12px]">{account.label}</span>
                </label>)}
              </Fragment>)}
              {!view.roster.bots.length && <p className="px-1 text-xs text-muted">{t("sharing.apps.createBotFirst")}</p>}
            </div>}
          </div>;
        })}
      </div>
    </section>
    {others.length > 0 && <section aria-label={t("sharing.apps.availableLabel")} className="flex flex-col gap-1">
      <h3>{t("sharing.apps.available")}</h3>
      <div className="share-list">
        {others.slice(0, 12).map((row) => <div key={row.id} className="share-row items-center">
          <ConnectorMark id={row.id} name={row.name} />
          <span className="share-row-copy"><strong>{row.name}</strong><span>{row.problem ?? row.description}</span></span>
          <button type="button" className="button" onClick={() => openConnectorSettings()}>{t("sharing.apps.connect")}</button>
        </div>)}
      </div>
    </section>}
    <Problem text={problem || loadProblem} />
  </ShareDialog>;
}
