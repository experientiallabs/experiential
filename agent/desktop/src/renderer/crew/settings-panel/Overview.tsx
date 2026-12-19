import { useEffect, useState } from "react";
import type { CrewPromptSection } from "../../../shared.js";
import { readAdvanced } from "../../components/SettingsDialog.js";
import { useCrewView } from "../view.js";
import { useSaver } from "./controls.js";
import { byteLength, formatCount, reachLines, tokenEstimate } from "./overview-lines.js";
import { useT } from "../locales/use-locale.js";

/** Reads a host value for a bot, again whenever `key` changes; `undefined` while loading, `null` on failure. */
function useHost<T>(read: () => Promise<T>, key: unknown): T | null | undefined {
  const [value, setValue] = useState<T | null | undefined>(undefined);
  useEffect(() => {
    let live = true;
    read().then((next) => { if (live) setValue(next); }, () => { if (live) setValue(null); });
    return () => { live = false; };
  }, [key]); // `read` is a fresh closure each render; `key` decides when to read again.
  return value;
}

/**
 * The head of a bot's settings list, two short lines (N6): what it does (the start of its standing
 * instructions) and what it can reach (its folder, apps and the browser).
 */
export function BotSummary() {
  const t = useT();
  const { bot } = useSaver();
  const { state } = useCrewView();
  const connectors = useHost(() => window.desktop.connectors(), bot.conversationId);
  const selections = state.conversations.find((conversation) => conversation.id === bot.conversationId)?.connectors ?? [];
  const apps = [...new Set(selections.map((selection) => connectors?.find((entry) => entry.id === selection.id)?.name ?? selection.id))];
  const does = bot.personality.trim().split("\n")[0]!.trim();
  const reach = reachLines(bot, apps, state.browserChats.includes(bot.conversationId)).join(" · ");
  return <>
    {does ? <p title={bot.personality.trim()}>{does}</p> : <p className="crew-settings-muted">{t("crew.profile.noPersonality")}</p>}
    <p title={reach}>{reach}</p>
  </>;
}

/** What the bot's model is sent, section by section, with its size: technical detail, so Advanced mode only. */
export function PromptPreview() {
  const t = useT();
  const { bot } = useSaver();
  const [advanced] = useState(readAdvanced);
  const sections = useHost<CrewPromptSection[]>(() => advanced ? window.desktop.crew.promptPreview(bot.id) : Promise.resolve([]), bot);
  if (!advanced) return null;
  if (sections === undefined) return <p className="crew-settings-muted">{t("shellui.overview.previewLoading")}</p>;
  if (sections === null) return <p className="crew-settings-error">{t("shellui.overview.previewFailed")}</p>;
  const bytes = sections.reduce((total, section) => total + byteLength(section.text), 0);
  return <details className="crew-overview-preview">
    <summary>{t("shellui.overview.previewSummary", { bytes: formatCount(bytes), tokens: formatCount(tokenEstimate(bytes)) })}</summary>
    {sections.map((section, index) => <details key={`${index}-${section.label}`} className="crew-overview-prompt">
      <summary><span>{section.label}</span><span className="crew-settings-muted">{t("shellui.overview.bytes", { bytes: formatCount(byteLength(section.text)) })}</span></summary>
      <pre tabIndex={0}>{section.text}</pre>
    </details>)}
  </details>;
}
