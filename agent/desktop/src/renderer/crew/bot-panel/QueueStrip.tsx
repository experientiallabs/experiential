import { useEffect, useState } from "react";
import type { CrewQueueItem } from "../../../shared.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { oneLine, queueActions, queueReasonText, threadLimitOf } from "./model.js";

let defaultLimit: Promise<number | null> | null = null;
/** The app's default thread limit, read once per window. */
export function useDefaultThreadLimit(): number | null {
  const [limit, setLimit] = useState<number | null>(null);
  useEffect(() => {
    let current = true;
    defaultLimit ??= window.desktop.crew.settings().then((settings) => settings.defaultThreadLimit, () => { defaultLimit = null; return null; });
    void defaultLimit.then((value) => { if (current) setLimit(value); });
    return () => { current = false; };
  }, []);
  return limit;
}

/** The reason line for a waiting message, with its bot's name and limit. */
export function useQueueReason(): (item: CrewQueueItem) => string {
  const view = useCrewView();
  const fallback = useDefaultThreadLimit();
  return (item) => {
    const bot = view.roster.bots.find((entry) => entry.id === item.botId);
    return queueReasonText(item, bot?.name ?? "The bot", threadLimitOf(bot, fallback), bot?.archivedAt != null);
  };
}

/** Send now / Retry / Remove for one waiting message. */
export function QueueItemActions({ item }: { item: CrewQueueItem }) {
  const shell = useCrewShell();
  const { sendNow, retry } = queueActions(item);
  const text = oneLine(item.prompt, 60);
  return <span className="crew-queue-actions">
    {sendNow && <button type="button" aria-label={`Send now: ${text}`} onClick={() => void shell.run(() => window.desktop.crew.steerQueued(item.id))}>Send now</button>}
    {retry && <button type="button" aria-label={`Retry: ${text}`} onClick={() => void shell.run(() => window.desktop.crew.retryQueued(item.id))}>Retry</button>}
    <button type="button" aria-label={`Remove waiting message: ${text}`} onClick={() => void shell.run(() => window.desktop.crew.cancelQueued(item.id))}>Remove</button>
  </span>;
}

/** The open conversation's waiting messages, above the message box. Renders nothing when none wait. */
export function QueueStrip({ conversationId }: { conversationId: string | null }) {
  const shell = useCrewShell();
  const reason = useQueueReason();
  const items = conversationId ? shell.queue.filter((item) => item.conversationId === conversationId) : [];
  if (!items.length) return null;
  return <section className="crew-queue-strip" role="region" aria-label="Waiting messages">
    {items.map((item, index) => <div key={item.id} className="crew-queue-row" data-failed={item.reason === "failed" ? "" : undefined}>
      <div className="crew-queue-copy">
        <span className="crew-queue-label">Queued ({index + 1} of {items.length})</span>
        <span className="crew-queue-text" title={item.prompt}>{oneLine(item.prompt, 200)}</span>
        <span className="crew-queue-reason">{reason(item)}</span>
      </div>
      <QueueItemActions item={item} />
    </div>)}
  </section>;
}
