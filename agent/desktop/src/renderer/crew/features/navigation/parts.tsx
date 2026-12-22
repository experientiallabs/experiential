import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import type { CrewChat, Turn } from "../../../../shared.js";
import { IconButton, Segmented, SettingsRow, SettingsSection } from "../../../ui/index.js";
import { useSidebarIcons } from "../../../components/sidebar-layout.js";
import { mergeTurns } from "../../../events.js";
import { Section } from "../../sidebar/Section.js";
import { RowAvatar, useConversationRows } from "../../inbox/InboxThreads.js";
import { isMac, shortTime, useCrewShell } from "../../shell.js";
import { useCrewView } from "../../view.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import type { CrewBot } from "../../../../shared.js";
import { chatApi } from "../../chat/useConversation.js";
import { turnEnding, type EndingKind } from "../../chat/ending/classify.js";
import { goBack, goForward, useHistory, visitChat } from "./history.js";

/** Records the open chat in the view history. Renders nothing. */
export function HistoryRecorder({ view }: { view: CrewView }) {
  const key = view.selected ? `${view.selected.kind}:${view.selected.id}:${view.selected.thread ?? ""}` : "";
  useEffect(() => { visitChat(view.selected); }, [key]);
  usePendingInsert(view);
  return null;
}

/** Back and Forward through the chats and pages opened this session. */
export function HistoryButtons() {
  const t = useT();
  const view = useCrewView();
  const { canBack, canForward } = useHistory();
  return <span className="crew-history">
    <IconButton size={24} label={t("nav.back")} icon={<ChevronLeft size={15} />} disabled={!canBack} onClick={() => goBack(view.select)} />
    <IconButton size={24} label={t("nav.forward")} icon={<ChevronRight size={15} />} disabled={!canForward} onClick={() => goForward(view.select)} />
  </span>;
}

/** Text waiting for a conversation's message box, put in once that conversation's chat is open. */
let pendingInsert: { conversationId: string; text: string } | null = null;
function usePendingInsert(view: CrewView) {
  useEffect(() => {
    const pending = pendingInsert;
    if (!pending || pending.conversationId !== view.conversationId) return;
    const frame = requestAnimationFrame(() => { pendingInsert = null; view.insert(pending.text); });
    return () => cancelAnimationFrame(frame);
  }, [view.conversationId, view]);
}

/**
 * The sidebar's Recent conversations: what is working first (with its step), then the latest ones
 * (with when they last changed). It appears once two conversations have run. Opening a row only
 * selects it: the sidebar keeps its scroll and folds.
 */
export function RecentConversations({ view }: { view: CrewView }) {
  const t = useT();
  const shell = useCrewShell();
  const rows = useConversationRows();
  const ran = new Set(view.state.conversations.filter((entry) => entry.runs.length > 0).map((entry) => entry.id));
  const working = new Set(view.state.active.map((run) => run.conversationId));
  const shown = rows.filter((row) => ran.has(row.conversationId) || working.has(row.conversationId))
    .sort((a, b) => Number(working.has(b.conversationId)) - Number(working.has(a.conversationId)) || b.updatedAt - a.updatedAt).slice(0, 5);
  if (shown.length < 2) return null;
  return <Section title={t("nav.recent")}>
    {shown.map((row) => {
      const busy = working.has(row.conversationId);
      return <button key={row.conversationId} type="button" className="crew-recent-row" aria-current={sameChat(view.selected, row.chat) ? "page" : undefined}
        onClick={() => view.select(row.chat)}>
        <RowAvatar row={row} />
        <span className="crew-recent-title">{row.chat.kind === "channel" ? row.title.replace(/^#/, "") : row.title}</span>
        <span className="crew-recent-meta" data-working={busy || undefined}>{busy ? shell.status(row.chat).step ?? t("shellui.status.working") : shortTime(row.updatedAt)}</span>
      </button>;
    })}
  </Section>;
}
const sameChat = (a: CrewChat | null, b: CrewChat) => !!a && a.kind === b.kind && a.id === b.id && (a.thread ?? "") === (b.thread ?? "");

/** Endings that leave a job unfinished: it failed, was stopped or cut off, or the connection dropped. */
const UNFINISHED: ReadonlySet<EndingKind> = new Set(["stopped", "stalled", "failed", "interrupted", "stream_dropped", "out_of_credits", "spend_limit", "model_unavailable",
  "rate_limited", "too_large", "restart_limit", "run_limit"]);
interface Job { chat: CrewChat; conversationId: string; title: string; reason: string; lastRun: string | null }

/**
 * A bot's unfinished jobs, under its panel's Activity: each conversation whose last turn did not
 * finish (failed, stopped, dropped) or waits on the person, with Open, Continue and Redo.
 */
export function UnfinishedJobs({ bot }: { bot: CrewBot }) {
  const t = useT();
  const view = useCrewView();
  const [turns, setTurns] = useState<Record<string, Turn[]>>({});
  const ids = [bot.conversationId, ...bot.threads];
  const working = new Set(view.state.active.map((run) => run.conversationId));
  const updated = view.state.conversations.filter((entry) => ids.includes(entry.id)).map((entry) => `${entry.id}:${entry.updatedAt}`).join(" ");
  useEffect(() => {
    let current = true;
    void Promise.all(ids.map(async (id) => [id, mergeTurns([], await window.desktop.history(id).catch(() => []))] as const))
      .then((loaded) => { if (current) setTurns(Object.fromEntries(loaded)); });
    return () => { current = false; };
    // Read again when a run of this bot ends: its last turn may have just failed or been stopped.
  }, [bot.id, updated, ids.filter((id) => working.has(id)).join(" ")]);
  const jobs: Job[] = ids.flatMap((id): Job[] => {
    if (working.has(id)) return [];
    const chat: CrewChat = id === bot.conversationId ? { kind: "bot", id: bot.id } : { kind: "bot", id: bot.id, thread: id };
    const title = id === bot.conversationId ? bot.name : view.state.conversations.find((entry) => entry.id === id)?.title || t("shellui.inbox.newConversation");
    if (view.reviews.some((review) => review.conversationId === id)) return [{ chat, conversationId: id, title, reason: t("nav.waitsOnYou"), lastRun: null }];
    const last = turns[id]?.at(-1);
    if (!last) return [];
    const ending = turnEnding(last);
    return UNFINISHED.has(ending.kind) ? [{ chat, conversationId: id, title, reason: ending.title, lastRun: last.id }] : [];
  });
  if (!jobs.length) return null;
  return <section className="crew-jobs" aria-label={t("nav.unfinished")}>
    <h3 className="crew-jobs-title">{t("nav.unfinished")}</h3>
    <ul>{jobs.map((job) => <li key={job.conversationId} className="crew-jobs-row">
      <span className="crew-jobs-copy"><strong>{job.title}</strong><span>{job.reason}</span></span>
      <span className="crew-jobs-actions" role="group" aria-label={job.title}>
        <button type="button" onClick={() => view.select(job.chat)}>{t("nav.open")}</button>
        <button type="button" onClick={() => { pendingInsert = { conversationId: job.conversationId, text: t("nav.continueDraft") }; view.select(job.chat); }}>{t("nav.continue")}</button>
        {job.lastRun && <button type="button" onClick={() => { view.select(job.chat); void chatApi.regenerate(job.chat, job.lastRun!).catch((error: Error) => view.report(error.message)); }}>{t("nav.redo")}</button>}
      </span>
    </li>)}</ul>
  </section>;
}

/** Settings, General: the full sidebar or its icon column (the same switch as Mod+\\). */
export function SidebarSetting() {
  const t = useT();
  const [icons, setIcons] = useSidebarIcons();
  return <SettingsSection>
    <SettingsRow title={t("nav.sidebar")} description={t("nav.sidebarHint", { mod: isMac ? "⌘" : "Ctrl" })}>
      <Segmented<"full" | "icons"> label={t("nav.sidebar")} value={icons ? "icons" : "full"} onChange={(value) => setIcons(value === "icons")}
        options={[{ value: "full", label: t("nav.sidebarFull") }, { value: "icons", label: t("nav.sidebarIcons") }]} />
    </SettingsRow>
  </SettingsSection>;
}
