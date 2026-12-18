import { useContext, useEffect, useState } from "react";
import type { CrewQueueItem } from "../../../shared.js";
import { useCrewShell } from "../shell.js";
import { useT } from "../locales/use-locale.js";
import { CrewViewContext, useCrewView } from "../view.js";
import { oneLine, queueActions, queueReasonText, threadLimitOf } from "./model.js";

let defaultLimit: Promise<number | null> | null = null;
/** The app's default thread limit, read once per window. */
export function useDefaultThreadLimit(): number | null {
  const [limit, setLimit] = useState<number | null>(null);
  useEffect(() => {
    let current = true;
    if (typeof window.desktop?.crew?.settings !== "function") return;
    defaultLimit ??= window.desktop.crew.settings().then((settings) => settings.defaultThreadLimit, () => { defaultLimit = null; return null; });
    void defaultLimit.then((value) => { if (current) setLimit(value); });
    return () => { current = false; };
  }, []);
  return limit;
}

/** The reason line for a waiting message, with its bot's name and limit. */
export function useQueueReason(): (item: CrewQueueItem) => string {
  const t = useT();
  const view = useCrewView();
  const fallback = useDefaultThreadLimit();
  return (item) => {
    const bot = view.roster.bots.find((entry) => entry.id === item.botId);
    return queueReasonText(item, bot?.name ?? t("crew.app.theBot"), threadLimitOf(bot, fallback), bot?.archivedAt != null);
  };
}

/** Send now / Retry / Remove for one waiting message. */
export function QueueItemActions({ item }: { item: CrewQueueItem }) {
  const t = useT();
  const shell = useCrewShell();
  const { sendNow, retry } = queueActions(item);
  const text = oneLine(item.prompt, 60);
  return <span className="crew-queue-actions">
    {sendNow && <button type="button" aria-label={t("shellui.queue.sendNowLabel", { text })} onClick={() => void shell.run(() => window.desktop.crew.steerQueued(item.id))}>{t("shellui.queue.sendNow")}</button>}
    {retry && <button type="button" aria-label={t("shellui.queue.retryLabel", { text })} onClick={() => void shell.run(() => window.desktop.crew.retryQueued(item.id))}>{t("queue.retry")}</button>}
    <button type="button" aria-label={t("shellui.queue.removeLabel", { text })} onClick={() => void shell.run(() => window.desktop.crew.cancelQueued(item.id))}>{t("common.remove")}</button>
  </span>;
}

/**
 * Why a waiting message of the chat's queue list has not started, in the person's language, or null
 * when the list's own heading says it (busy: next in line; stopped: waiting for you).
 */
export function useWaitingReason(): (item: Pick<CrewQueueItem, "reason" | "botId" | "problem">) => string | null {
  const t = useT();
  // The composer also renders outside the Crew window (tests, previews): no roster there, no names.
  const view = useContext(CrewViewContext);
  const fallback = useDefaultThreadLimit();
  return (item) => {
    const bot = view?.roster.bots.find((entry) => entry.id === item.botId);
    const name = bot?.name ?? t("crew.app.theBot");
    switch (item.reason) {
      case "paused": return bot?.archivedAt != null ? t("queue.archived", { name }) : t("hold.paused", { name });
      case "cap": return t("hold.cap", { name });
      case "limit": { const limit = threadLimitOf(bot, fallback); return limit ? t("queue.limit", { count: limit }) : t("queue.limitAny"); }
      case "failed": return t("queue.failed", { problem: item.problem?.trim() || "?" });
      case "busy": case "stopped": return null;
    }
  };
}
