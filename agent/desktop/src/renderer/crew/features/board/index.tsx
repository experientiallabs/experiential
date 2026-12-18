import type { CrewRoster } from "../../../../shared.js";
import { BOARD_STATUS_LABELS, BOARD_STATUSES, column, type BoardCard } from "../../../../main/crew-features/board-model.js";
import { isOpen } from "../../../../main/crew-features/board-problems.js";
import { BotAvatar } from "../../Avatar.js";
import { Section } from "../../CrewSidebar.js";
import { headerActions } from "../../slots/header.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { sidebarSections } from "../../slots/sidebar.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { BoardPage } from "./BoardPage.js";
import { DispatchPauseNote } from "./DispatchPause.js";
import { ProblemsPage } from "./ProblemsPage.js";
import { boardApi, cardByShortId, openBoard, openProblems, problemText, useBoardCards, useBoardPage, useBoardSettings, useProblems } from "./state.js";

/** The sidebar's Work section: the board (what waits on you) and the problems to look at. */
function WorkSection({ view }: { view: CrewView }) {
  const cards = useBoardCards();
  const problems = (useProblems() ?? []).filter(isOpen);
  const page = useBoardPage();
  const settings = useBoardSettings();
  useCrewFeatureEvent("board", "problem", (payload) => view.report((payload as { message: string }).message));
  const waiting = cards?.filter((card) => card.status === "waiting").length ?? 0;
  const open = cards?.filter((card) => card.status !== "done").length ?? 0;
  const line = waiting ? `${waiting} waiting on you` : open ? `${open} open ${open === 1 ? "card" : "cards"}` : "Track work across bots";
  return <Section title="Work">
    <button className="crew-row" aria-current={page.open === "board" ? "page" : undefined} onClick={() => openBoard()} aria-label={`Board${waiting ? `, ${waiting} waiting on you` : ""}`}>
      <span className="crew-row-copy"><strong>Board</strong>{settings?.dispatchPause ? <DispatchPauseNote compact /> : <span>{line}</span>}</span>
    </button>
    <button className="crew-row" aria-current={page.open === "problems" ? "page" : undefined} onClick={() => openProblems()}
      aria-label={`Problems to look at${problems.length ? `, ${problems.length} open` : ""}`}>
      <span className="crew-row-copy"><strong>Problems to look at</strong><span data-tone={problems.length ? "problem" : undefined}>{problems.length ? `${problems.length} open` : "None"}</span></span>
    </button>
  </Section>;
}

function WorkOverlay({ view }: { view: CrewView }) {
  const page = useBoardPage();
  if (page.open === "board") return <BoardPage key={page.nonce} view={view} />;
  if (page.open === "problems") return <ProblemsPage key={page.nonce} view={view} />;
  return null;
}

/** A compact card line under its column heading, used by the profile tab. */
function CardRow({ card }: { card: BoardCard }) {
  return <button type="button" className="board-row" onClick={() => openBoard({ cardId: card.id })}>
    <span className="truncate">{card.title}</span>{card.run && <span className="board-row-status">Working</span>}
  </button>;
}

function ProfileBoard({ filter, open }: { filter: (card: BoardCard) => boolean; open: () => void }) {
  const cards = (useBoardCards() ?? []).filter(filter);
  const groups = BOARD_STATUSES.map((status) => ({ status, cards: column(cards, status) })).filter((group) => group.cards.length);
  return <div className="board-profile">
    {groups.length ? groups.map((group) => <section key={group.status} aria-label={BOARD_STATUS_LABELS[group.status]}>
      <h3>{BOARD_STATUS_LABELS[group.status]}</h3>
      {group.cards.map((card) => <CardRow key={card.id} card={card} />)}
    </section>) : <p className="text-xs text-muted">No cards.</p>}
    <button type="button" className="button self-start" onClick={open}>Open board</button>
  </div>;
}

/** The card a board tool added, moved or changed, as it stands now. */
function ToolCard({ output, done, error, args, roster }: { output: string; done: boolean; error: boolean; args: Record<string, unknown>; roster: CrewRoster }) {
  const cards = useBoardCards();
  const card = done && !error ? cardByShortId(cards, output) : undefined;
  if (!done) return <section className="crew-handoff board-tool" aria-label="Board card"><span className="text-xs text-muted">Updating the board...</span></section>;
  if (error) return <section className="crew-handoff board-tool" aria-label="Board card"><span className="text-xs text-muted">{output.replace(/^board_[a-z_]+: /, "")}</span></section>;
  const owner = roster.bots.find((bot) => bot.id === card?.ownerId);
  const title = card?.title ?? (typeof args.title === "string" ? args.title : "Card");
  return <section className="crew-handoff board-tool" aria-label={`Board card ${title}`}>
    <div className="board-tool-title">{title}</div>
    <div className="board-tool-meta">
      {owner && <><BotAvatar bot={owner} size={18} /><span>{owner.name}</span></>}
      <span>{card ? BOARD_STATUS_LABELS[card.status] : "No longer on the board"}</span>
      <button type="button" className="board-link ml-auto" onClick={() => openBoard(card ? { cardId: card.id } : {})}>Open board</button>
    </div>
  </section>;
}

/**
 * The open chat's work in the window header: what its bot is working on, what needs the person, or
 * what is next. Nothing when it has no cards.
 */
function WorkStatus({ view }: { view: CrewView }) {
  const cards = useBoardCards() ?? [];
  const mine = cards.filter((card) => view.bot ? card.ownerId === view.bot.id : view.channel ? card.channelId === view.channel.id : false);
  const working = mine.find((card) => card.run);
  const waiting = column(mine, "waiting")[0];
  const next = column(mine, "todo").find((card) => card.autoStart && card.ownerId);
  const [label, card] = working ? [`${roster(view, working.ownerId)} working: `, working] : waiting ? ["Needs you: ", waiting] : next ? ["Up next: ", next] : [null, null];
  if (!card) return null;
  return <button type="button" className="board-status" data-tone={waiting && !working ? "waiting" : undefined} onClick={() => openBoard({ cardId: card.id })}
    title={`${label}${card.title}`}><span className="shrink-0">{label}</span><span className="truncate">{card.title}</span></button>;
}
const roster = (view: CrewView, id: string | null) => view.roster.bots.find((bot) => bot.id === id)?.name ?? "A bot";

/** Settings: whether assigned cards start on their own, and who gets problem reports. */
function BoardSettingsSection({ view }: { view: CrewView }) {
  const settings = useBoardSettings();
  const save = (patch: Parameters<typeof boardApi.setSettings>[0]) => void boardApi.setSettings(patch).catch((error) => view.report(problemText(error)));
  if (!settings) return null;
  return <div className="board-settings">
    <label className="board-check"><input type="checkbox" checked={settings.autoDispatch} onChange={(event) => save({ autoDispatch: event.target.checked })} />
      Start a bot's work when a card is assigned to it</label>
    <label className="board-inline-field">Report problems to
      <select value={settings.reportTo ?? ""} onChange={(event) => save({ reportTo: event.target.value || null })}>
        <option value="">Nobody</option>
        {view.roster.bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}</option>)}
      </select>
    </label>
  </div>;
}

sidebarSections.register({ id: "board", order: 40, render: (view) => <WorkSection key="board" view={view} /> });
overlays.register({ id: "board", order: 20, render: (view) => <WorkOverlay key="board" view={view} /> });
headerActions.register({ id: "board-status", order: 30, render: (view) => <WorkStatus key="board-status" view={view} /> });
settingsSections.register({ id: "board", label: "Board", render: (view) => <BoardSettingsSection view={view} /> });
profileTabs.register({ id: "board", label: "Board", appliesTo: ["bot", "channel"], render: ({ bot, channel }) => bot
  ? <ProfileBoard filter={(card) => card.ownerId === bot.id} open={() => openBoard({ ownerId: bot.id })} />
  : <ProfileBoard filter={(card) => card.channelId === channel?.id} open={() => openBoard({ channelId: channel?.id })} /> });
for (const tool of ["board_add_card", "board_move_card", "board_update_card"]) {
  messageRenderers.register(toolRenderer({ id: tool.replaceAll("_", "-"), tool, render: ({ tool: call, view }) =>
    <ToolCard output={call.output} done={call.done} error={call.error} args={call.args} roster={view.roster} /> }));
}
