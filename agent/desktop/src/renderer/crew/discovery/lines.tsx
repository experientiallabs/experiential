import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { connectorDirectory } from "../../../connector-directory.js";
import type { ConnectorStatus, CrewBot, Turn } from "../../../shared.js";
import { openConnectorSettings } from "../../components/connector-fixes.js";
import { openSettings } from "../../components/SettingsDialog.js";
import { readResult } from "../features/memory/MemoryCard.js";
import { connectInChat } from "../features/connect/regrant.js";
import { Button, IconButton } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { openProfileTab } from "../slots/profile-tabs.js";
import type { CrewView } from "../slots/types.js";
import { promptOf } from "./automate.js";
import { exposed, markNudge, unlock, useDiscovery } from "./store.js";

/** Whether a turn saved something to memory. */
export const savedMemory = (turn: Turn) => turn.events.some((event) => event.type === "tool_end" && event.name === "memory_update" && !event.isError);

/** Where a turn's last save went: what you told every bot (About you), a team's memory, or the bot's own. */
export function memorySavedTo(turn: Turn): "person" | "channel" | "bot" {
  const saved = turn.events.findLast((event) => event.type === "tool_end" && event.name === "memory_update" && !event.isError);
  const owner = saved?.type === "tool_end" ? readResult(saved.output).change?.owner.kind : undefined;
  return owner ?? "bot";
}
const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
/** A connector of the directory the message or the reply names (product names read the same in every language). */
/** The app's own connectors (main/connectors.ts `builtins`), then the directory's. */
const CONNECTOR_NAMES: readonly string[] = ["GitHub", "Slack", ...connectorDirectory.map((entry) => entry.name.trim())];
/** The connector id of a name `namedConnector` found. */
export function connectorIdNamed(name: string): string {
  return name === "GitHub" ? "github" : name === "Slack" ? "slack" : connectorDirectory.find((entry) => entry.name.trim() === name)?.id ?? name.toLowerCase();
}
export function namedConnector(...texts: string[]): string | null {
  const text = texts.join("\n");
  for (const name of CONNECTOR_NAMES) {
    if (name.length >= 4 && new RegExp(`(?<![\\p{L}\\p{N}])${escape(name)}(?![\\p{L}\\p{N}])`, "iu").test(text)) return name;
  }
  return null;
}

/**
 * One quiet line under the latest reply, at the moment it matters, until it is put away: "Ada will
 * remember this." after a first save to memory (See memory), "Connect Slack" when the talk names an app
 * the bot could reach. Never on installs that turn hints off.
 */
export function DiscoveryLine({ turn, text, running, speaker, view }: { turn: Turn; text: string; running: boolean; speaker?: CrewBot; view: CrewView }) {
  const t = useT();
  const discovery = useDiscovery();
  const [connecting, setConnecting] = useState<"busy" | "done" | null>(null);
  // The app's connectors, read once a line could name one (undefined until read; a failed read shows no line).
  const [rows, setRows] = useState<ConnectorStatus[] | undefined>(undefined);
  const latest = !running && view.turns.at(-1)?.id === turn.id;
  useEffect(() => {
    if (!latest) return;
    let live = true;
    const read = () => window.desktop.connectors().then((next) => { if (live) setRows(next); }, () => {});
    void read();
    // Connected in Settings meanwhile: the line turns into "Let Ada use it" (or goes once the bot has it).
    const stop = window.desktop.onEvent((event) => { if (event.type === "connectors-changed") void read(); });
    return () => { live = false; stop(); };
  }, [latest, turn.id]);
  if (running || !discovery || discovery.hintsOff || view.turns.at(-1)?.id !== turn.id) return null;
  const name = speaker?.name ?? view.bot?.name ?? "";
  if (savedMemory(turn) && !discovery.nudges.memory) {
    // The line names, and the link opens, where the fact was actually saved.
    const where = memorySavedTo(turn);
    const open = () => where === "person" ? openSettings("crew-about-you") : openProfileTab(where === "channel" ? "team-memory" : "memory");
    return <div className="crew-discovery-line" data-line="memory" data-saved-to={where}>
      <span>{where === "person" ? t("discovery.rememberedAboutYou") : where === "channel" ? t("knowledge.memory.savedToTeam") : t("discovery.remembered", { name })}</span>
      <Button size="sm" variant="ghost" onClick={() => { markNudge("memory", "acted"); open(); }}>{where === "person" ? t("discovery.seeAboutYou") : t("discovery.seeMemory")}</Button>
      <IconButton size={24} label={t("discovery.closeTip")} icon={<X size={14} />} onClick={() => markNudge("memory", "closed")} />
    </div>;
  }
  const named = connecting || (!exposed(discovery, "connectors") && !discovery.nudges.connect) ? namedConnector(promptOf(turn), text) : null;
  // The app as the bot sees it: a bot that already has it gets no line; one connected in the app but not given to this bot gets "Let Ada use it".
  const botId = speaker?.id ?? view.bot?.id ?? null;
  const conversationId = (speaker ?? view.bot)?.conversationId;
  const granted = (view.state.conversations.find((entry) => entry.id === conversationId)?.connectors ?? []).some((entry) => named !== null && entry.id === connectorIdNamed(named));
  const appConnected = named !== null && !!rows?.some((row) => row.id === connectorIdNamed(named) && row.configured && (row.accounts ?? []).some((account) => !account.signedOut));
  const app = named && rows !== undefined && (connecting === "done" || !granted) ? named : null;
  if (app) {
    // One click: the sign-in starts here and the bot that answered may use the app once it is done.
    const connect = async () => {
      setConnecting("busy"); unlock("connectors");
      try { setConnecting(await connectInChat(connectorIdNamed(app), botId, openConnectorSettings) === "connected" ? "done" : null); }
      catch { setConnecting(null); openConnectorSettings(connectorIdNamed(app)); }
      finally { markNudge("connect", "acted"); }
    };
    return <div className="crew-discovery-line" data-line="connect">
      {connecting === "done" ? <span role="status">{botId ? t("cred.botCanUse", { bot: name }) : t("cred.connected")}</span>
        : connecting === "busy" ? <span role="status">{t("cred.browser")}</span>
        : <Button size="sm" variant="ghost" onClick={() => void connect()}>{appConnected && botId ? t("discovery.letUseApp", { bot: name, app }) : t("discovery.connectApp", { app })}</Button>}
      <IconButton size={24} label={t("discovery.closeTip")} icon={<X size={14} />} onClick={() => { setConnecting(null); markNudge("connect", "closed"); }} />
    </div>;
  }
  return null;
}
