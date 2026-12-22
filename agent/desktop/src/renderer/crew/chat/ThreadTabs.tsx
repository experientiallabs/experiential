import { useState } from "react";
import { Pin, Plus, X } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { botThreads } from "../bot-panel/model.js";
import { metaOf } from "../sidebar/folders.js";
import { useCrewShell } from "../shell.js";
import type { CrewView } from "../slots/types.js";
import { useT } from "../locales/use-locale.js";
import { useChatPreferences } from "./preferences.js";

/** The most threads a strip shows; the rest are in the sidebar and the Threads tab. */
const TABS_SHOWN = 8;
const HIDDEN_KEY = "crew-thread-tabs-hidden";

function readHidden(): Set<string> {
  try { return new Set(JSON.parse(localStorage.getItem(HIDDEN_KEY) ?? "[]") as string[]); } catch { return new Set(); }
}
function saveHidden(hidden: Set<string>): void {
  try { localStorage.setItem(HIDDEN_KEY, JSON.stringify([...hidden].slice(-500))); } catch { /* Kept for this session. */ }
}

/**
 * With Settings, Chat, Thread tabs on: the open bot's threads as tabs over its chat (the main one
 * first, pinned next), each with its working dot, a + for a new thread and a Hide button. Shown only
 * once the bot has a second thread. A hidden tab comes back when its thread is opened again.
 */
export function ThreadTabs({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const shell = useCrewShell();
  const { threadTabs } = useChatPreferences();
  const [hidden, setHidden] = useState(readHidden);
  if (!threadTabs) return null;
  const current = view.conversationId;
  const rows = botThreads(bot, view.state.conversations).open.filter((row) => row.main || row.conversationId === current || (!metaOf(bot, row.conversationId).done && !hidden.has(row.conversationId)));
  if (rows.length < 2) return null;
  const ordered = [...rows.filter((row) => row.main), ...rows.filter((row) => !row.main && metaOf(bot, row.conversationId).pinned), ...rows.filter((row) => !row.main && !metaOf(bot, row.conversationId).pinned)].slice(0, TABS_SHOWN);
  const hide = (id: string) => {
    const next = new Set(hidden).add(id);
    setHidden(next); saveHidden(next);
    if (id === current) view.select({ kind: "bot", id: bot.id });
  };
  const open = (id: string) => {
    if (hidden.has(id)) { const next = new Set(hidden); next.delete(id); setHidden(next); saveHidden(next); }
    view.select(ordered.find((row) => row.conversationId === id)!.chat);
  };
  return <div className="crew-thread-tabs" role="tablist" aria-label={t("shellui.folders.threadsOf", { name: bot.name })}>
    {ordered.map((row) => {
      const selected = row.conversationId === current;
      const working = view.state.active.some((run) => run.conversationId === row.conversationId);
      const pinned = !row.main && metaOf(bot, row.conversationId).pinned === true;
      return <div key={row.conversationId} className="crew-thread-tab" data-selected={selected || undefined}>
        <button type="button" role="tab" aria-selected={selected} title={row.title}
          aria-label={`${row.title}${pinned ? t("chatActions.pinnedSuffix") : ""}${working ? t("crew.sidebar.labelWorking") : ""}`}
          onClick={() => open(row.conversationId)}>
          {pinned && <Pin size={11} aria-hidden="true" className="flex-none text-muted" />}
          <span className="truncate">{row.title}</span>
          {working && <span className="crew-sb-working" aria-hidden="true" />}
        </button>
        {!row.main && <button type="button" className="crew-thread-tab-hide" aria-label={t("chatActions.hideTab", { title: row.title })} onClick={() => hide(row.conversationId)}><X size={12} /></button>}
      </div>;
    })}
    <button type="button" className="crew-thread-tab-new icon-button" aria-label={t("shellui.threads.new")} onClick={() => void shell.newThread(bot.id)}><Plus size={14} /></button>
  </div>;
}
