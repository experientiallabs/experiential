import { useCallback, useState, type MouseEvent } from "react";
import { MoreHorizontal } from "lucide-react";
import { PROBLEM_LIMITS, isOpen, problemLine, whoName, type Problem } from "../../../../main/crew-features/board-problems.js";
import { BotAvatar, ChannelAvatar } from "../../Avatar.js";
import { ChatMenu, type MenuAction } from "../../ChatMenu.js";
import type { CrewView } from "../../slots/types.js";
import { PageFrame } from "./PageFrame.js";
import { currentLocale, t as translate, useT } from "../../locales/use-locale.js";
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
  const { roster } = view;
  const [menu, setMenu] = useState<{ problem: Problem; at: { x: number; y: number } } | null>(null);
  const closeMenu = useCallback(() => setMenu(null), []);
  const name = (id: string | null) => roster.bots.find((bot) => bot.id === id)?.name;
  const act = (action: () => Promise<unknown>) => void action().catch((error) => view.report(problemText(error)));
  const open = problems.filter(isOpen), closed = problems.filter((problem) => !isOpen(problem)).slice(0, 10);
  const openMenu = (event: MouseEvent, problem: Problem) => {
    event.preventDefault();
    const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
    setMenu({ problem, at: event.type === "contextmenu" && event.clientX ? { x: event.clientX, y: event.clientY } : { x: box.right - 180, y: box.bottom } });
  };
  const menuActions = (problem: Problem): MenuAction[] => [
    ...roster.bots.filter((bot) => bot.id !== problem.botId).map((bot): MenuAction => ({ id: `ask-${bot.id}`, label: t("teams.problems.askLook", { name: bot.name }), run: () => act(() => boardApi.reportProblem(problem.id, bot.id)) })),
    { id: "dismiss", label: t("teams.problems.dismiss"), separated: true, run: () => act(() => boardApi.dismissProblem(problem.id)) },
  ];

  function row(problem: Problem) {
    const bot = roster.bots.find((entry) => entry.id === problem.botId);
    const status = statusLine(problem, name);
    const live = isOpen(problem);
    const retryBlocked = problem.status === "retrying" ? t("teams.problems.retryingNow") : problem.retries >= PROBLEM_LIMITS.retries ? t("teams.problems.tried", { count: PROBLEM_LIMITS.retries }) : null;
    const chatRecord = problem.chat.kind === "bot" ? roster.bots.find((entry) => entry.id === problem.chat.id) : roster.channels.find((entry) => entry.id === problem.chat.id);
    return <li key={problem.id} className="board-problem" data-closed={live ? undefined : ""} aria-label={`${whoName(roster, problem)}: ${problemLine(problem.error)}`}>
      {bot ? <BotAvatar bot={bot} size={28} /> : <ChannelAvatar size={28} />}
      <div className="board-problem-copy">
        <strong>{whoName(roster, problem)}: {problemLine(problem.error)}</strong>
        <span className="board-meta-line">
          {problem.chat.kind === "channel"
            ? t(`teams.problems.${problem.kind}Channel`, { name: roster.channels.find((entry) => entry.id === problem.chat.id)?.name ?? t("teams.problems.removed") })
            : t(`teams.problems.${problem.kind}Own`)}
          {problem.count > 1 ? ` · ${t("teams.problems.times", { count: problem.count })}` : ""} · {time(problem.lastAt)}
        </span>
        {status && <span className="board-meta-line" data-tone={problem.muted && live ? "problem" : undefined}>{status}</span>}
      </div>
      <div className="board-problem-actions">
        {live && <button type="button" className="button" disabled={!!retryBlocked} title={retryBlocked ?? undefined} onClick={() => act(() => boardApi.retryProblem(problem.id))}>
          {retryBlocked && problem.status !== "retrying" ? retryBlocked : t("teams.problems.tryAgain")}</button>}
        {chatRecord && <button type="button" className="button" onClick={() => { view.select(problem.chat); closeBoard(); }}>{t("teams.map.openChat")}</button>}
        {live && <button type="button" className="icon-button" aria-label={t("teams.problems.more", { name: whoName(roster, problem) })} aria-haspopup="menu" onClick={(event) => openMenu(event, problem)}><MoreHorizontal size={14} /></button>}
      </div>
    </li>;
  }

  const actions = <label className="board-inline-field">{t("teams.problems.reportTo")}
    <select aria-label={t("teams.problems.reportTo")} value={settings?.reportTo ?? ""} onChange={(event) => act(() => boardApi.setSettings({ reportTo: event.target.value || null }))}>
      <option value="">{t("teams.board.nobody")}</option>
      {roster.bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}</option>)}
    </select>
  </label>;
  return <PageFrame label={t("teams.problems.title")} actions={actions} layered={!!menu}>{() => <div className="board-problems">
    {open.length ? <ol aria-label={t("teams.problems.open")}>{open.map(row)}</ol>
      : <p className="board-empty">{t("teams.problems.empty")}</p>}
    {closed.length > 0 && <section aria-label={t("teams.problems.closedLabel")}><h2>{t("teams.problems.closed")}</h2><ol>{closed.map(row)}</ol></section>}
    {menu && <ChatMenu label={t("teams.problems.actions")} at={menu.at} actions={menuActions(menu.problem)} close={closeMenu} />}
  </div>}</PageFrame>;
}
