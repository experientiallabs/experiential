import { useState } from "react";
import type { ConnectCardData } from "../../../../main/crew-features/connect.js";
import { ConnectorMark, useConnectors } from "../../../components/Connectors.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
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
function ConnectCard({ data, view }: { data: ConnectCardData; view: CrewView }) {
  const t = useT();
  const { rows } = useConnectors();
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [continued, setContinued] = useState(false);
  const row = rows.find((entry) => entry.id === data.connector.id);
  const bot = view.roster.bots.find((entry) => entry.id === data.botId);
  const chosen = view.state.conversations.find((conversation) => conversation.id === bot?.conversationId)?.connectors ?? [];
  const granted = chosen.some((entry) => entry.id === data.connector.id);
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
  });
  const step = continued ? t("sharing.connect.continued") : granted ? t("sharing.connect.ready") : connected ? t("sharing.connect.needsAccess", { bot: data.botName }) : pending ? t("sharing.connect.browser") : t("sharing.connect.notConnected");
  // The related apps sit inside the sentence wherever the language puts them.
  const [alsoBefore, alsoAfter = ""] = t("sharing.connect.also").split("{names}");
  return <section className="crew-handoff share-card-chat" aria-label={t("sharing.connect.named", { name: data.connector.name })}>
    <div className="flex items-center gap-3">
      <ConnectorMark id={data.connector.id} name={data.connector.name} />
      <span className="min-w-0 flex-1"><strong className="block text-[13px]">{data.connector.name}</strong><span className="block truncate text-xs text-muted">{data.connector.description}</span></span>
      <span className="text-xs text-muted">{step}</span>
    </div>
    {data.reason && <p className="text-[13px] leading-6 text-ink-soft">{data.reason}</p>}
    {!continued && <div className="flex flex-wrap gap-2">
      {!connected && (row ? <button className="button primary" disabled={busy || pending} onClick={() => void act(() => window.desktop.connect(data.connector.id))}>{pending ? t("sharing.connect.waiting") : t("sharing.connect.named", { name: data.connector.name })}</button>
        : <button className="button" onClick={() => openSettings("connectors")}>{t("sharing.connect.open")}</button>)}
      {connected && !granted && <button className="button primary" disabled={busy || !bot} onClick={() => void grant()}>{t("sharing.connect.grant", { name: data.botName })}</button>}
      {granted && <button className="button primary" disabled={busy} onClick={() => void resume()}>{t("common.continue")}</button>}
    </div>}
    {data.related.length > 0 && !granted && <p className="text-xs text-muted">{alsoBefore}{data.related.map((entry, index) => <span key={entry.id}>{index ? ", " : ""}<button className="underline" title={entry.description} onClick={() => openSettings("connectors")}>{entry.name}</button></span>)}{alsoAfter}</p>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}

messageRenderers.register(toolRenderer({ id: "connect-card", tool: "request_connector", render: ({ tool, view }) => {
  const data = tool.done && !tool.error ? parse(tool.output) : null;
  return data ? <ConnectCard data={data} view={view} /> : <section className="crew-handoff"><p className="text-xs text-muted">{tool.done ? tool.output.split("\n")[0] : t("sharing.connect.looking")}</p></section>;
} }));
