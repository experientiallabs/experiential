import { useCallback, useState, type MouseEvent } from "react";
import { MoreHorizontal } from "lucide-react";
import { PROBLEM_LIMITS, isOpen, locationLabel, problemLine, whoName, type Problem } from "../../../../main/crew-features/board-problems.js";
import { BotAvatar, ChannelAvatar } from "../../Avatar.js";
import { ChatMenu, type MenuAction } from "../../ChatMenu.js";
import type { CrewView } from "../../slots/types.js";
import { PageFrame } from "./PageFrame.js";
import { boardApi, closeBoard, problemText, shortDate, useBoardSettings, useProblems } from "./state.js";

const time = (at: number) => `${shortDate(at)}, ${new Date(at).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" })}`;

/** What is happening to a problem now, in a few words. */
function statusLine(problem: Problem, name: (id: string | null) => string | undefined): string | null {
  if (problem.status === "retrying") return "Trying again";
  if (problem.status === "reported") return `Sent to ${name(problem.reportTo) ?? "a bot"}`;
  if (problem.status === "queued") return `Waiting for ${name(problem.reportTo) ?? "a bot"} to be free`;
  if (problem.status === "resolved") return "Fixed";
  if (problem.status === "dismissed") return "Dismissed";
  if (problem.muted) return `Not reported again: more than ${PROBLEM_LIMITS.muteAfter} in an hour`;
  return null;
}

/** "Problems to look at": one row per chat whose run failed, stalled or could not start. */
export function ProblemsPage({ view }: { view: CrewView }) {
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
    ...roster.bots.filter((bot) => bot.id !== problem.botId).map((bot): MenuAction => ({ id: `ask-${bot.id}`, label: `Ask ${bot.name} to look`, run: () => act(() => boardApi.reportProblem(problem.id, bot.id)) })),
    { id: "dismiss", label: "Dismiss", separated: true, run: () => act(() => boardApi.dismissProblem(problem.id)) },
  ];

  function row(problem: Problem) {
    const bot = roster.bots.find((entry) => entry.id === problem.botId);
    const status = statusLine(problem, name);
    const live = isOpen(problem);
    const retryBlocked = problem.status === "retrying" ? "Trying again now" : problem.retries >= PROBLEM_LIMITS.retries ? `Tried ${PROBLEM_LIMITS.retries} times` : null;
    const chatRecord = problem.chat.kind === "bot" ? roster.bots.find((entry) => entry.id === problem.chat.id) : roster.channels.find((entry) => entry.id === problem.chat.id);
    return <li key={problem.id} className="board-problem" data-closed={live ? undefined : ""} aria-label={`${whoName(roster, problem)}: ${problemLine(problem.error)}`}>
      {bot ? <BotAvatar bot={bot} size={28} /> : <ChannelAvatar size={28} />}
      <div className="board-problem-copy">
        <strong>{whoName(roster, problem)}: {problemLine(problem.error)}</strong>
        <span className="board-meta-line">
          {problem.kind === "stalled" ? "Stalled" : problem.kind === "start" ? "Could not start" : "Failed"} {locationLabel(roster, problem.chat)}
          {problem.count > 1 ? ` · ${problem.count} times` : ""} · {time(problem.lastAt)}
        </span>
        {status && <span className="board-meta-line" data-tone={problem.muted && live ? "problem" : undefined}>{status}</span>}
      </div>
      <div className="board-problem-actions">
        {live && <button type="button" className="button" disabled={!!retryBlocked} title={retryBlocked ?? undefined} onClick={() => act(() => boardApi.retryProblem(problem.id))}>
          {retryBlocked && problem.status !== "retrying" ? retryBlocked : "Try again"}</button>}
        {chatRecord && <button type="button" className="button" onClick={() => { view.select(problem.chat); closeBoard(); }}>Open chat</button>}
        {live && <button type="button" className="icon-button" aria-label={`More for ${whoName(roster, problem)}'s problem`} aria-haspopup="menu" onClick={(event) => openMenu(event, problem)}><MoreHorizontal size={14} /></button>}
      </div>
    </li>;
  }

  const actions = <label className="board-inline-field">Report problems to
    <select aria-label="Report problems to" value={settings?.reportTo ?? ""} onChange={(event) => act(() => boardApi.setSettings({ reportTo: event.target.value || null }))}>
      <option value="">Nobody</option>
      {roster.bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}</option>)}
    </select>
  </label>;
  return <PageFrame label="Problems to look at" actions={actions} layered={!!menu}>{() => <div className="board-problems">
    {open.length ? <ol aria-label="Open problems">{open.map(row)}</ol>
      : <p className="board-empty">Nothing to look at. When a bot's run fails or stalls, it shows up here.</p>}
    {closed.length > 0 && <section aria-label="Closed problems"><h2>Closed</h2><ol>{closed.map(row)}</ol></section>}
    {menu && <ChatMenu label="Problem actions" at={menu.at} actions={menuActions(menu.problem)} close={closeMenu} />}
  </div>}</PageFrame>;
}
