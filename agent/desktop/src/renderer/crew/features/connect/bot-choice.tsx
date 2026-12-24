import { useState } from "react";
import type { ConnectorStatus } from "../../../../shared.js";
import { serverBots } from "../../../components/ConnectorServers.js";
import { Button, Checkbox } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { useCrewView } from "../../view.js";
import { grantToBot } from "./regrant.js";

const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** Whether a server is a custom one that no bot uses yet, in a crew that has bots to give it to. */
function useNeeded(row: ConnectorStatus | undefined): boolean {
  const view = useCrewView();
  if (!row?.custom || !view.roster.bots.length) return false;
  return !view.roster.bots.some((bot) => view.state.conversations.find((entry) => entry.id === bot.conversationId)?.connectors?.some((choice) => choice.id === row.id));
}

/**
 * Which bots can use a server, asked in its own row as it turns on: one line, a check per bot with the
 * first one chosen, and the action. Nothing goes to a bot the person did not tick.
 */
function Chooser({ row, action, run, close }: { row: ConnectorStatus; action: string; run(): Promise<unknown>; close(): void }) {
  const t = useT();
  const view = useCrewView();
  const bots = view.roster.bots.filter((bot) => !bot.archivedAt);
  const [chosen, setChosen] = useState<string[]>(() => bots.slice(0, 1).map((bot) => bot.id));
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  async function apply() {
    setBusy(true); setProblem("");
    try {
      await run();
      for (const id of chosen) await grantToBot(id, row.id);
      await view.refresh();
      close();
    } catch (error) { setProblem(messageOf(error)); } finally { setBusy(false); }
  }
  return <fieldset className="server-bots" aria-label={t("onboard.server.whichBots", { name: row.name })}>
    <legend>{t("onboard.server.whichBots", { name: row.name })}</legend>
    <div className="server-bots-list">{bots.map((bot) => <Checkbox key={bot.id} label={bot.name} checked={chosen.includes(bot.id)}
      onChange={(event) => setChosen(event.target.checked ? [...chosen, bot.id] : chosen.filter((id) => id !== bot.id))} />)}</div>
    <div className="server-bots-actions">
      <Button size="sm" variant="ghost" disabled={busy} onClick={close}>{t("classic.settings.common.cancel")}</Button>
      <Button size="sm" variant="primary" disabled={busy || !chosen.length} onClick={() => void apply()}>{action}</Button>
    </div>
    {problem && <p role="alert" className="connector-note connector-problem">{problem}</p>}
  </fieldset>;
}

serverBots.useNeeded = useNeeded;
serverBots.Chooser = Chooser;
