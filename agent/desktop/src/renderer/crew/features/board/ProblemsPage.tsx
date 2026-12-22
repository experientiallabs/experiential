import { useCallback, useState, type MouseEvent } from "react";
import { CircleAlert, MoreHorizontal } from "lucide-react";
import { PROBLEM_LIMITS, isOpen, problemLine, whoName, type Problem } from "../../../../main/crew-features/board-problems.js";
import { BotAvatar, ChannelAvatar } from "../../Avatar.js";
import { Button, EmptyState, IconButton, Menu, rectOf, Select, type Anchor, type MenuEntry } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { PageShell } from "../../workspace/PageShell.js";
import { currentLocale, t as translate, useT } from "../../locales/use-locale.js";
import { useCrewShell } from "../../shell.js";
import { messageKey } from "../../../../crew-chat-branches.js";
import { requestChat } from "../../chat/commands-bus.js";
import { boardApi, closeBoard, problemText, shortDate, useBoardSettings, useProblems } from "./state.js";

const time = (at: number) => translate("teams.problems.when", { date: shortDate(at), time: new Date(at).toLocaleTimeString(currentLocale(), { hour: "numeric", minute: "2-digit" }) });

/** What is happening to a problem now, in a few words. */
function statusLine(problem: Problem, name: (id: string | null) => string | undefined): string | null {
  if (problem.status === "retrying") return translate("teams.problems.retrying");
  if (problem.status === "reported") return translate("teams.problems.sentTo", { name: name(problem.reportTo) ?? translate("teams.problems.aBot") });
  if (problem.status === "queued") return translate("teams.problems.queued", { name: name(problem.reportTo) ?? translate("teams.problems.aBot") });
  if (problem.status === "resolved") return translate("teams.problems.fixed");
  if (problem.status === "dismissed") return translate("teams.problems.dismissed");
  if (problem.muted) return translate("teams.problems.muted", { count: PROBLEM_LIMITS.muteAfter });
  return null;
}

/** "Problems to look at": one row per chat whose run failed, stalled or could not start. */
export function ProblemsPage({ view }: { view: CrewView }) {
  const t = useT();
  const problems = useProblems() ?? [];
  const settings = useBoardSettings();
  // With no choice made, problems go to the crew's Chief of Staff.
  const chief = useCrewShell().crewSettings?.chiefId ?? null;
  const chiefName = view.roster.bots.find((bot) => bot.id === chief)?.name;
  const { roster } = view;
  const [menu, setMenu] = useState<{ problem: Problem; at: Anchor } | null>(null);
  const closeMenu = useCallback(() => setMenu(null), []);
  const name = (id: string | null) => roster.bots.find((bot) => bot.id === id)?.name;
  const act = (action: () => Promise<unknown>) => void action().catch((error) => view.report(problemText(error)));
  const open = problems.filter(isOpen), closed = problems.filter((problem) => !isOpen(problem)).slice(0, 10);
  const openMenu = (event: MouseEvent, problem: Problem) => {
    event.preventDefault();
    setMenu({ problem, at: event.type === "contextmenu" && event.clientX ? { x: event.clientX, y: event.clientY } : rectOf(event.currentTarget as HTMLElement) });
  };
  const menuEntries = (problem: Problem): MenuEntry[] => {
    const asks = roster.bots.filter((bot) => bot.id !== problem.botId).map((bot): MenuEntry => ({ id: `ask-${bot.id}`, label: t("teams.problems.askLook", { name: bot.name }), run: () => act(() => boardApi.reportProblem(problem.id, bot.id)) }));
    return [...asks, ...(asks.length ? [{ kind: "separator" as const, id: "dismiss-separator" }] : []),
      { id: "dismiss", label: t("teams.problems.dismiss"), run: () => act(() => boardApi.dismissProblem(problem.id)) }];
  };

  /** Opens the chat of the bot the problem went to, at its report turn. */
  function openReport(problem: Problem) {
    const reporter = roster.bots.find((entry) => entry.id === problem.reportTo);
    if (!reporter || !problem.reportRunId) return;
    view.select({ kind: "bot", id: reporter.id });
    closeBoard();
    const key = messageKey(problem.reportRunId, "bot");
    // The chat mounts and loads its turns first; ask again until it can scroll there.
    for (const wait of [200, 600, 1500]) setTimeout(() => requestChat({ type: "reveal", key, conversationId: reporter.conversationId }), wait);
  }

  function row(problem: Problem) {
    const bot = roster.bots.find((entry) => entry.id === problem.botId);
    const status = statusLine(problem, name);
    const live = isOpen(problem);
    const retryBlocked = problem.status === "retrying" ? t("teams.problems.retryingNow") : problem.retries >= PROBLEM_LIMITS.retries ? t("teams.problems.tried", { count: PROBLEM_LIMITS.retries }) : null;
    const reporter = roster.bots.find((entry) => entry.id === problem.reportTo);
    const chatRecord = problem.chat.kind === "bot" ? roster.bots.find((entry) => entry.id === problem.chat.id) : roster.channels.find((entry) => entry.id === problem.chat.id);
    return <li key={problem.id} className="board-problem" data-closed={live ? undefined : ""} aria-label={`${whoName(roster, problem)}: ${problemLine(problem.error)}`}>
      {bot ? <BotAvatar bot={bot} size={32} /> : <ChannelAvatar size={32} />}
      <div className="board-problem-copy">
        <strong>{problemLine(problem.error)}</strong>
        <span className="board-meta-line">
          {whoName(roster, problem)} · {problem.threadTitle ? t(`teams.problems.${problem.kind}Thread`, { title: problem.threadTitle }) : problem.chat.kind === "channel"
            ? t(`teams.problems.${problem.kind}Channel`, { name: roster.channels.find((entry) => entry.id === problem.chat.id)?.name ?? t("teams.problems.removed") })
            : t(`teams.problems.${problem.kind}Own`)}
          {problem.count > 1 ? ` · ${t("teams.problems.times", { count: problem.count })}` : ""} · {time(problem.lastAt)}
        </span>
        {status && <span className="board-meta-line" data-tone={problem.muted && live ? "problem" : undefined}>{status}</span>}
        {reporter && problem.reportLine && <span className="board-problem-report"><span>{reporter.name}: {problem.reportLine}</span>
          <button type="button" className="board-link" onClick={() => openReport(problem)}>{t("teams.problems.openReport")}</button></span>}
      </div>
      <div className="board-problem-actions">
        {live && <Button size="sm" disabled={!!retryBlocked} title={retryBlocked ?? undefined} onClick={() => act(() => boardApi.retryProblem(problem.id))}>
          {retryBlocked && problem.status !== "retrying" ? retryBlocked : t("teams.problems.tryAgain")}</Button>}
        {chatRecord && <Button size="sm" onClick={() => { view.select(problem.chat); closeBoard(); }}>{t("teams.map.openChat")}</Button>}
        {live && <IconButton size={28} label={t("teams.problems.more", { name: whoName(roster, problem) })} aria-haspopup="menu" icon={<MoreHorizontal size={14} />} onClick={(event) => openMenu(event, problem)} />}
      </div>
    </li>;
  }

  const actions = <span className="board-inline-field">{t("teams.problems.reportTo")}
    <Select variant="chip" label={t("teams.problems.reportTo")} value={settings?.reportTo ?? ""} onChange={(value) => act(() => boardApi.setSettings({ reportTo: value || null }))}
      options={[{ value: "", label: chiefName ? t("teams.problems.chiefDefault", { name: chiefName }) : t("teams.board.nobody") }, ...roster.bots.map((bot) => ({ value: bot.id, label: bot.name }))]} />
  </span>;
  // Who problems go to matters once there are problems (or a choice was already made).
  const showActions = open.length + closed.length > 0 || !!settings?.reportTo || !!chiefName;
  return <PageShell title={t("teams.problems.title")} actions={showActions ? actions : undefined} layered={!!menu} close={closeBoard} chat={view.selected}>
    {open.length ? <ol aria-label={t("teams.problems.open")}>{open.map(row)}</ol>
      : <EmptyState layout="page" icon={<CircleAlert size={20} />}>{t("teams.problems.empty")}</EmptyState>}
    {closed.length > 0 && <section className="board-problems-closed" aria-label={t("teams.problems.closedLabel")}><h2>{t("teams.problems.closed")}</h2><ol>{closed.map(row)}</ol></section>}
    {menu && <Menu label={t("teams.problems.actions")} anchor={menu.at} align="end" entries={menuEntries(menu.problem)} close={closeMenu} />}
  </PageShell>;
}
