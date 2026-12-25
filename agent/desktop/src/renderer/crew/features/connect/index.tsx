import { useCallback, useEffect, useState } from "react";
import type { ConnectApi, ConnectCardData, ConnectRequest } from "../../../../main/crew-features/connect.js";
import { inboxSections } from "../../slots/inbox.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { ConnectorMark, useConnectors } from "../../../components/Connectors.js";
import { serverRowNotes } from "../../../components/ConnectorServers.js";
import { useCrewView } from "../../view.js";
import { openConnectorSettings, signInFailedText } from "../../../components/connector-fixes.js";
import { connectInChat } from "./regrant.js";
import "./bot-choice.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { Button, Card } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { t, useT } from "../../locales/use-locale.js";

const MARKER = "crew-connect-card ";
const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

function parse(output: string): ConnectCardData | null {
  if (!output.startsWith(MARKER)) return null;
  const end = output.indexOf("\n");
  try { return JSON.parse(output.slice(MARKER.length, end >= 0 ? end : undefined)) as ConnectCardData; } catch { return null; }
}

/** A bot asked for an app: connect it with the app's usual flow, give the bot access, and continue. */
function ConnectCard({ data, view, continued: done }: { data: ConnectCardData; view: CrewView; continued?: () => void }) {
  const t = useT();
  const { rows } = useConnectors();
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [continued, setContinued] = useState(false);
  const row = rows.find((entry) => entry.id === data.connector.id);
  const bot = view.roster.bots.find((entry) => entry.id === data.botId);
  const chosen = view.state.conversations.find((conversation) => conversation.id === bot?.conversationId)?.connectors ?? [];
  // Granted means this bot holds the app's current sign-in: one that ended and was signed in again is asked anew.
  const live = new Set((row?.accounts ?? []).filter((entry) => !entry.signedOut).map((entry) => entry.connectionId));
  const granted = chosen.some((entry) => entry.id === data.connector.id && live.has(entry.connectionId));
  const connected = !!row?.connectionId;
  const pending = !!row?.pending;
  async function act(action: () => Promise<unknown>) {
    setBusy(true); setProblem("");
    try { await action(); await view.refresh(); } catch (error) { setProblem(messageOf(error)); } finally { setBusy(false); }
  }
  const grant = () => act(() => window.desktop.crew.setConnectors(data.botId, [...chosen.map((entry) => `${entry.id}/${entry.connectionId}`), data.connector.id]));
  const resume = () => act(async () => {
    await window.desktop.crew.send(data.chat, t("sharing.connect.resume", { connector: data.connector.name, bot: data.botName }));
    setContinued(true);
    done?.();
  });
  const step = continued ? t("sharing.connect.continued") : granted ? t("sharing.connect.ready") : connected ? t("sharing.connect.needsAccessShort", { bot: data.botName }) : pending ? t("sharing.connect.browser") : t("sharing.connect.notConnected");
  // The related apps sit inside the sentence wherever the language puts them.
  const [alsoBefore, alsoAfter = ""] = t("sharing.connect.also").split("{names}");
  return <Card className="crew-handoff share-card-chat" aria-label={t("sharing.connect.named", { name: data.connector.name })}>
    <div className="flex items-center gap-3">
      <ConnectorMark id={data.connector.id} name={data.connector.name} />
      <span className="min-w-0 flex-1">
        <span className="flex min-w-0 items-baseline gap-2"><strong className="text-[13px] font-semibold">{data.connector.name}</strong><span className="truncate text-xs text-muted">{step}</span></span>
        <span className="block truncate text-xs text-muted">{data.connector.description}</span>
      </span>
    </div>
    {data.reason && <p className="text-[13px] leading-6 text-ink-soft">{data.reason}</p>}
    {!continued && <div className="flex flex-wrap gap-2">
      {/* Connect signs in and lets the bot that asked use it, in one step: the person answered that bot's own ask. */}
      {!connected && (row ? <Button size="sm" variant="primary" disabled={busy || pending} onClick={() => void act(() => connectInChat(data.connector.id, bot ? data.botId : null, openConnectorSettings))}>{pending ? t("sharing.connect.waiting") : t("sharing.connect.named", { name: data.connector.name })}</Button>
        : <Button size="sm" variant="ghost" onClick={() => openConnectorSettings(data.connector.id)}>{t("sharing.connect.open")}</Button>)}
      {connected && !granted && <Button size="sm" variant="primary" disabled={busy || !bot} onClick={() => void grant()}>{t("sharing.connect.grant", { name: data.botName })}</Button>}
      {granted && <Button size="sm" variant="primary" disabled={busy} onClick={() => void resume()}>{t("common.continue")}</Button>}
    </div>}
    {data.related.length > 0 && !granted && <p className="text-xs text-muted">{alsoBefore}{data.related.map((entry, index) => <span key={entry.id}>{index ? ", " : ""}<button className="ui-link" title={entry.description} onClick={() => openConnectorSettings(entry.id)}>{entry.name}</button></span>)}{alsoAfter}</p>}
    {!continued && !connected && !pending && row && signInFailedText(t, row) && <p role="alert" className="text-xs text-danger">{signInFailedText(t, row)}</p>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </Card>;
}

messageRenderers.register(toolRenderer({ id: "connect-card", tool: "request_connector", render: ({ tool, view }) => {
  const data = tool.done && !tool.error ? parse(tool.output) : null;
  return data ? <ConnectCard data={data} view={view} /> : <Card className="crew-handoff"><p className="text-xs text-muted">{tool.done ? tool.output.split("\n")[0] : t("sharing.connect.looking")}</p></Card>;
} }));

/**
 * GP-42: under each of your MCP servers in Settings, which bots use it ("Only for Nova") and, for a
 * command server, that it runs on this computer.
 */
serverRowNotes.use = (row) => {
  const view = useCrewView();
  const users = view.roster.bots.filter((bot) => view.state.conversations.find((entry) => entry.id === bot.conversationId)?.connectors?.some((choice) => choice.id === row.id));
  const who = !users.length ? t("connectors.row.noBot") : users.length === 1 ? t("connectors.row.onlyFor", { bot: users[0]!.name })
    : users.length <= 3 ? t("connectors.row.usedBy", { names: users.map((bot) => bot.name).join(", ") }) : t("connectors.row.usedByCount", { count: users.length });
  return row.server?.transport === "stdio" ? t("connectors.row.local", { who }) : who;
};
const connectApi = crewFeature<ConnectApi>("connect");

/** The Inbox's "Apps to connect": a bot's request for an app, answered with the chat card's own steps, or put away. */
function InboxConnect({ view, query }: { view: CrewView; query: string }) {
  const t = useT();
  const [requests, setRequests] = useState<ConnectRequest[]>([]);
  const reload = useCallback(() => void connectApi.requests().then(setRequests, () => setRequests([])), []);
  useEffect(reload, [reload]);
  useCrewFeatureEvent("connect", "requests", reload);
  const words = query.trim().toLowerCase();
  const shown = requests.filter((entry) => !words || `${entry.card.connector.name} ${entry.card.botName} ${entry.card.reason}`.toLowerCase().includes(words));
  if (!shown.length) return null;
  const settle = (id: string) => void connectApi.settle(id).then(reload, () => {});
  return <section className="crew-inbox-section" aria-label={t("roster.inbox.connect")}>
    <h3 className="crew-inbox-label">{t("roster.inbox.connect")}</h3>
    <ul className="crew-inbox-list">{shown.map((entry) => <li key={entry.id} className="crew-inbox-login">
      <p className="crew-inbox-login-title">{t("roster.inbox.connectAsks", { name: entry.card.botName, app: entry.card.connector.name })}</p>
      <ConnectCard data={entry.card} view={view} continued={() => settle(entry.id)} />
      <div className="crew-card-actions"><span className="flex-1" /><Button size="sm" variant="ghost" onClick={() => settle(entry.id)}>{t("logins.card.notNow")}</Button></div>
    </li>)}</ul>
  </section>;
}

inboxSections.register({ id: "connect-apps", order: 5, waitsOnYou: true, render: ({ view, query }) => <InboxConnect view={view} query={query} /> });
