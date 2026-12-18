import { SquareKanban } from "lucide-react";
import type { CrewRoster } from "../../../../shared.js";
import { BOARD_STATUS_LABELS, BOARD_STATUSES, column, type BoardCard } from "../../../../main/crew-features/board-model.js";
import { BotAvatar } from "../../Avatar.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { sidebarSections } from "../../slots/sidebar.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { BoardPage } from "./BoardPage.js";
import { cardByShortId, openBoard, useBoardCards, useBoardPage } from "./state.js";

/** The sidebar's Board row: what waits on the user, else how many cards are open. */
function BoardEntry({ view }: { view: CrewView }) {
  const cards = useBoardCards();
  const page = useBoardPage();
  useCrewFeatureEvent("board", "problem", (payload) => view.report((payload as { message: string }).message));
  const waiting = cards?.filter((card) => card.status === "waiting").length ?? 0;
  const open = cards?.filter((card) => card.status !== "done").length ?? 0;
  const line = waiting ? `${waiting} waiting on you` : open ? `${open} open ${open === 1 ? "card" : "cards"}` : "Track work across bots";
  return <div className="crew-section board-entry">
    <button className="crew-row" aria-current={page.open ? "page" : undefined} onClick={() => openBoard()} aria-label={`Board${waiting ? `, ${waiting} waiting on you` : ""}`}>
      <span aria-hidden="true" className="crew-avatar" data-channel="" style={{ width: 30, height: 30 }}><SquareKanban size={15} /></span>
      <span className="crew-row-copy"><strong>Board</strong><span>{line}</span></span>
    </button>
  </div>;
}

function BoardOverlay({ view }: { view: CrewView }) {
  const page = useBoardPage();
  return page.open ? <BoardPage key={page.nonce} view={view} /> : null;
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

sidebarSections.register({ id: "board", order: 40, render: (view) => <BoardEntry key="board" view={view} /> });
overlays.register({ id: "board", order: 20, render: (view) => <BoardOverlay key="board" view={view} /> });
profileTabs.register({ id: "board", label: "Board", appliesTo: ["bot", "channel"], render: ({ bot, channel }) => bot
  ? <ProfileBoard filter={(card) => card.ownerId === bot.id} open={() => openBoard({ ownerId: bot.id })} />
  : <ProfileBoard filter={(card) => card.channelId === channel?.id} open={() => openBoard({ channelId: channel?.id })} /> });
for (const tool of ["board_add_card", "board_move_card", "board_update_card"]) {
  messageRenderers.register(toolRenderer({ id: tool.replaceAll("_", "-"), tool, render: ({ tool: call, view }) =>
    <ToolCard output={call.output} done={call.done} error={call.error} args={call.args} roster={view.roster} /> }));
}
