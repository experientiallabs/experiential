import { useState } from "react";
import { X } from "lucide-react";
import { connectorDirectory } from "../../../connector-directory.js";
import type { CrewBot, Turn } from "../../../shared.js";
import { openConnectorSettings } from "../../components/connector-fixes.js";
import { connectInChat } from "../features/connect/regrant.js";
import { Button, IconButton } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { openProfileTab } from "../slots/profile-tabs.js";
import type { CrewView } from "../slots/types.js";
import { promptOf } from "./automate.js";
import { exposed, markNudge, unlock, useDiscovery } from "./store.js";

/** Whether a turn saved something to memory. */
export const savedMemory = (turn: Turn) => turn.events.some((event) => event.type === "tool_end" && event.name === "memory_update" && !event.isError);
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
  if (running || !discovery || discovery.hintsOff || view.turns.at(-1)?.id !== turn.id) return null;
  const name = speaker?.name ?? view.bot?.name ?? "";
  if (savedMemory(turn) && !discovery.nudges.memory) {
    return <div className="crew-discovery-line" data-line="memory">
      <span>{t("discovery.remembered", { name })}</span>
      <Button size="sm" variant="ghost" onClick={() => { markNudge("memory", "acted"); openProfileTab("memory"); }}>{t("discovery.seeMemory")}</Button>
      <IconButton size={24} label={t("discovery.closeTip")} icon={<X size={14} />} onClick={() => markNudge("memory", "closed")} />
    </div>;
  }
  const app = connecting || (!exposed(discovery, "connectors") && !discovery.nudges.connect) ? namedConnector(promptOf(turn), text) : null;
  if (app) {
    const botId = speaker?.id ?? view.bot?.id ?? null;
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
        : <Button size="sm" variant="ghost" onClick={() => void connect()}>{t("discovery.connectApp", { app })}</Button>}
      <IconButton size={24} label={t("discovery.closeTip")} icon={<X size={14} />} onClick={() => { setConnecting(null); markNudge("connect", "closed"); }} />
    </div>;
  }
  return null;
}
