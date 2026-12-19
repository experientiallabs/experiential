import type { CrewRoster } from "../../../../shared.js";
import { BOARD_STATUSES, column, type BoardCard } from "../../../../main/crew-features/board-model.js";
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
import { t as translate, useT } from "../../locales/use-locale.js";
import { Button, EmptyState, Select, SettingsRow, SettingsSection, Switch } from "../../../ui/index.js";
import { boardApi, cardByShortId, openBoard, openProblems, problemText, statusLabel, useBoardCards, useBoardPage, useBoardSettings, useProblems } from "./state.js";

/** The sidebar's Work section: the board (what waits on you) and the problems to look at. */
function WorkSection({ view }: { view: CrewView }) {
  const t = useT();
  const cards = useBoardCards();
  const problems = (useProblems() ?? []).filter(isOpen);
  const page = useBoardPage();
  const settings = useBoardSettings();
  useCrewFeatureEvent("board", "problem", (payload) => view.report((payload as { message: string }).message));
  const waiting = cards?.filter((card) => card.status === "waiting").length ?? 0;
  const open = cards?.filter((card) => card.status !== "done").length ?? 0;
  const line = waiting ? t("teams.work.waiting", { count: waiting }) : open ? t("teams.work.openCards", { count: open }) : t("teams.work.track");
  return <Section title={t("teams.work.title")}>
    <button className="crew-row" aria-current={page.open === "board" ? "page" : undefined} onClick={() => openBoard()} aria-label={waiting ? t("teams.work.boardWaiting", { count: waiting }) : t("teams.board.title")}>
      <span className="crew-row-copy"><strong>{t("teams.board.title")}</strong>{settings?.dispatchPause ? <DispatchPauseNote compact /> : <span>{line}</span>}</span>
    </button>
    <button className="crew-row" aria-current={page.open === "problems" ? "page" : undefined} onClick={() => openProblems()}
      aria-label={problems.length ? t("teams.work.problemsOpen", { count: problems.length }) : t("teams.problems.title")}>
      <span className="crew-row-copy"><strong>{t("teams.problems.title")}</strong><span>{problems.length ? t("teams.work.open", { count: problems.length }) : t("teams.board.none")}</span></span>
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
  const t = useT();
  return <button type="button" className="board-row" onClick={() => openBoard({ cardId: card.id })}>
    <span className="truncate">{card.title}</span>{card.run && <span className="board-row-status">{t("run.running")}</span>}
  </button>;
}

function ProfileBoard({ filter, open }: { filter: (card: BoardCard) => boolean; open: () => void }) {
  const t = useT();
  const cards = (useBoardCards() ?? []).filter(filter);
  const groups = BOARD_STATUSES.map((status) => ({ status, cards: column(cards, status) })).filter((group) => group.cards.length);
  return <div className="board-profile">
    {groups.length ? groups.map((group) => <section key={group.status} aria-label={statusLabel(group.status)}>
      <h3>{statusLabel(group.status)}</h3>
      {group.cards.map((card) => <CardRow key={card.id} card={card} />)}
    </section>) : <EmptyState>{t("teams.work.noCards")}</EmptyState>}
    <Button size="sm" className="self-start" onClick={open}>{t("teams.work.openBoard")}</Button>
  </div>;
}

/** The card a board tool added, moved or changed, as it stands now. */
function ToolCard({ output, done, error, args, roster }: { output: string; done: boolean; error: boolean; args: Record<string, unknown>; roster: CrewRoster }) {
  const t = useT();
  const cards = useBoardCards();
  const card = done && !error ? cardByShortId(cards, output) : undefined;
  if (!done) return <section className="crew-handoff board-tool" aria-label={t("teams.work.boardCard")}><span className="text-xs text-muted">{t("teams.work.updating")}</span></section>;
  if (error) return <section className="crew-handoff board-tool" aria-label={t("teams.work.boardCard")}><span className="text-xs text-muted">{output.replace(/^board_[a-z_]+: /, "")}</span></section>;
  const owner = roster.bots.find((bot) => bot.id === card?.ownerId);
  const title = card?.title ?? (typeof args.title === "string" ? args.title : t("teams.board.card"));
  return <section className="crew-handoff board-tool" aria-label={t("teams.work.boardCardNamed", { title })}>
    <header className="board-tool-head">
      <div className="board-tool-title">{title}</div>
      <Button size="sm" onClick={() => openBoard(card ? { cardId: card.id } : {})}>{t("teams.work.openBoard")}</Button>
    </header>
    <div className="board-tool-meta">
      {owner && <><BotAvatar bot={owner} size={18} /><span>{owner.name}</span></>}
      <span>{card ? statusLabel(card.status) : t("teams.work.gone")}</span>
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
  const [label, card] = working ? [translate("teams.work.statusWorking", { name: roster(view, working.ownerId) }), working] : waiting ? [translate("teams.work.statusNeedsYou"), waiting] : next ? [translate("teams.work.statusNext"), next] : [null, null];
  if (!card) return null;
  return <button type="button" className="board-status" data-tone={waiting && !working ? "waiting" : undefined} onClick={() => openBoard({ cardId: card.id })}
    title={`${label} ${card.title}`}><span className="shrink-0">{label}</span><span className="truncate">{card.title}</span></button>;
}
const roster = (view: CrewView, id: string | null) => view.roster.bots.find((bot) => bot.id === id)?.name ?? translate("shell.someone");

/** Settings: whether assigned cards start on their own, and who gets problem reports. */
function BoardSettingsSection({ view }: { view: CrewView }) {
  const t = useT();
  const settings = useBoardSettings();
  const save = (patch: Parameters<typeof boardApi.setSettings>[0]) => void boardApi.setSettings(patch).catch((error) => view.report(problemText(error)));
  if (!settings) return null;
  return <SettingsSection>
    <SettingsRow title={t("teams.work.autoDispatch")} controlId="board-auto-dispatch">
      <Switch id="board-auto-dispatch" checked={settings.autoDispatch} onChange={(event) => save({ autoDispatch: event.target.checked })} />
    </SettingsRow>
    <SettingsRow title={t("teams.problems.reportTo")} controlId="board-report-to">
      <Select id="board-report-to" label={t("teams.problems.reportTo")} value={settings.reportTo ?? ""} onChange={(value) => save({ reportTo: value || null })}
        options={[{ value: "", label: t("teams.board.nobody") }, ...view.roster.bots.map((bot) => ({ value: bot.id, label: bot.name }))]} />
    </SettingsRow>
  </SettingsSection>;
}

sidebarSections.register({ id: "board", order: 40, render: (view) => <WorkSection key="board" view={view} /> });
overlays.register({ id: "board", order: 20, render: (view) => <WorkOverlay key="board" view={view} /> });
headerActions.register({ id: "board-status", order: 30, render: (view) => <WorkStatus key="board-status" view={view} /> });
settingsSections.register({ id: "board", get label() { return translate("teams.board.title"); }, render: (view) => <BoardSettingsSection view={view} /> });
profileTabs.register({ id: "board", get label() { return translate("teams.board.title"); }, appliesTo: ["bot", "channel"], render: ({ bot, channel }) => bot
  ? <ProfileBoard filter={(card) => card.ownerId === bot.id} open={() => openBoard({ ownerId: bot.id })} />
  : <ProfileBoard filter={(card) => card.channelId === channel?.id} open={() => openBoard({ channelId: channel?.id })} /> });
for (const tool of ["board_add_card", "board_move_card", "board_update_card"]) {
  messageRenderers.register(toolRenderer({ id: tool.replaceAll("_", "-"), tool, render: ({ tool: call, view }) =>
    <ToolCard output={call.output} done={call.done} error={call.error} args={call.args} roster={view.roster} /> }));
}
