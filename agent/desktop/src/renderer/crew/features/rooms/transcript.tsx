import { useEffect, useRef, type ReactNode } from "react";
import { TimerOff } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import { MAX_GOAL_TURNS, type GoalRun, type RoomQueued, type RoomRow, type RoomRunMeta, type RoomState } from "../../../../crew-rooms.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView, TurnProps } from "../../slots/types.js";
import { replyText } from "../../chat/message-model.js";
import { goalStatusText, passed, relayed, relayLine } from "./model.js";
import { openThread, reloadChannel, roomsApi, useRoomState, viewRoom } from "./store.js";
import { currentLocale, t as translate, useT } from "../../locales/use-locale.js";
import { Card } from "../../../ui/index.js";

const time = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
const botOf = (view: CrewView, id: string | undefined): CrewBot | undefined => view.roster.bots.find((bot) => bot.id === id);

/** The open channel's metadata for one run. */
export function runMeta(props: TurnProps): RoomRunMeta | undefined {
  return viewRoom(props.view)?.runs[props.turn.id];
}

function RelayLine({ view, runId }: { view: CrewView; runId: string }) {
  const t = useT();
  const meta = useRoomState(view.channel?.id, openThread(view))?.runs[runId];
  if (!relayed(meta)) return null;
  const from = botOf(view, meta!.fromId);
  return <p className="crew-room-line">
    {from && <BotAvatar bot={from} size={20} />}
    <span>{relayLine(meta!, (id) => botOf(view, id)?.name ?? t("shell.someone"))}</span>
  </p>;
}

function AfterTurn({ props }: { props: TurnProps }) {
  const t = useT();
  const meta = useRoomState(props.view.channel?.id, openThread(props.view))?.runs[props.turn.id];
  const names = (meta?.addressees ?? []).map((id) => botOf(props.view, id)?.name).filter(Boolean);
  if (!meta?.routed && !names.length) return null;
  // "Picked automatically (90%) → Wren": one phrase, one arrow.
  return <p className="crew-room-line crew-room-after">
    {meta?.routed && <span title={t("teams.transcript.routedHint")}>{t("teams.transcript.routed", { percent: Math.round(meta.routed.probability * 100) })}</span>}
    {/* "Orin → Wren": who the reply named, after who wrote it. */}
    {names.length > 0 && <span>{botOf(props.view, meta?.botId)?.name ?? ""} → {new Intl.ListFormat(currentLocale(), { style: "narrow", type: "unit" }).format(names as string[])}</span>}
  </p>;
}

/** A finished channel turn whose whole reply is "(pass)": the room's own row says the member passed. */
export const passedTurn = (props: TurnProps) => !props.running && !!props.view.channel && passed(replyText(props.turn.events));
export const relayAbove = (props: TurnProps) => props.view.channel && !passedTurn(props) ? <RelayLine view={props.view} runId={props.turn.id} /> : null;
export const afterTurn = (props: TurnProps) => props.view.channel ? <AfterTurn props={props} /> : null;

/** Picked automatically ran out of time, so the lead answered: one quiet mark in the reply's header, its words in the tooltip. */
function RoutingTimedOut({ props }: { props: TurnProps }) {
  const t = useT();
  const meta = useRoomState(props.view.channel?.id, openThread(props.view))?.runs[props.turn.id];
  if (!meta?.routingTimedOut) return null;
  const words = t("onboard.routing.timedOut");
  return <span className="crew-msg-mark" role="img" aria-label={words} title={words} data-mark="routing-timeout"><TimerOff size={12} aria-hidden="true" /></span>;
}
export const routingHead = (props: TurnProps) => props.view.channel ? <RoutingTimedOut props={props} /> : null;

function Row({ view, row }: { view: CrewView; row: RoomRow }) {
  const t = useT();
  if (row.kind === "message") return <div className="crew-msg crew-msg-user"><div className="crew-bubble">{row.text}</div></div>;
  const bot = botOf(view, row.botId);
  const channel = view.channel;
  const fresh = row.kind === "context" && channel ? <button type="button" className="crew-room-link" onClick={() => {
    const from = openThread(view) ?? channel.conversationId;
    void roomsApi.continueFresh(channel.id, from).then((made) => { reloadChannel(channel.id); view.select({ kind: "channel", id: channel.id, thread: made.conversationId }); }, (error: Error) => view.report(error.message));
  }}>{t("teams.transcript.fresh")}</button> : null;
  return <p className="crew-room-line" data-kind={row.kind}>{bot && <BotAvatar bot={bot} size={20} />}<span>{row.text}</span>{fresh}<time>{time.format(row.at)}</time></p>;
}

/** One waiting message: its place in line ("2 of 3") and, first in line, who it waits for when that member works elsewhere. */
function Queued({ view, channelId, entry, position, count, busy }: { view: CrewView; channelId: string; entry: RoomQueued; position: number; count: number; busy?: string }) {
  const t = useT();
  const thread = openThread(view);
  return <div className="crew-room-queued">
    <span className="crew-room-queued-label">{count > 1 ? t("teams.transcript.queuedOf", { position, count }) : t("crew.sidebar.lineQueued")}</span>
    {busy && <span className="text-muted">{t("teams.transcript.busyElsewhere", { name: busy })}</span>}
    <span className="min-w-0 flex-1 truncate" title={entry.text}>{entry.text}</span>
    {entry.count > 1 && <span className="text-muted">{t("teams.transcript.messages", { count: entry.count })}</span>}
    <button className="crew-room-link" aria-label={t("teams.transcript.removeQueued", { text: entry.text.slice(0, 40) })}
      onClick={() => void roomsApi.unqueue(channelId, entry.id, thread).then(() => reloadChannel(channelId), (error: Error) => view.report(error.message))}>{t("common.remove")}</button>
  </div>;
}

export function GoalCard({ view, goal }: { view: CrewView; goal: GoalRun }) {
  const t = useT();
  const coordinator = botOf(view, goal.coordinatorId);
  return <Card className="crew-goal-card" data-status={goal.status} aria-label={t("teams.rooms.finishTogether")}>
    <div className="flex items-baseline gap-2">
      <strong>{t("teams.rooms.finishTogether")}</strong>
      <span className="crew-goal-status">{goalStatusText[goal.status]}</span>
      <span className="ms-auto text-xs text-muted tabular-nums">{t("teams.transcript.turnOf", { turn: goal.turn, total: goal.max || MAX_GOAL_TURNS })}</span>
    </div>
    <p className="crew-goal-text">{goal.goal}</p>
    <p className="text-xs text-muted">{[...coordinator ? [t("teams.rooms.coordinates", { name: coordinator.name })] : [], t("teams.transcript.started", { when: time.format(goal.startedAt) }), ...goal.endedAt ? [t("teams.transcript.ended", { when: time.format(goal.endedAt) })] : []].join(" · ")}</p>
    {goal.detail && <p className="mt-1 text-[12px]">{goal.detail}</p>}
  </Card>;
}

/** Renders nothing; asks the window to draw again when rows appear or go that it has not drawn yet. */
function Watch({ view, channelId, drawn }: { view: CrewView; channelId: string; drawn: string }) {
  const room = useRoomState(channelId, openThread(view));
  const latest = useRef(drawn);
  latest.current = drawn;
  const key = room ? signature(room) : drawn;
  useEffect(() => { if (key !== latest.current) void view.refresh().catch(() => {}); }, [key, view]);
  return null;
}
const signature = (room: RoomState) => [...room.rows.map((row) => row.id), ...room.queue.map((entry) => `${entry.id}:${entry.count}`), ...room.busy.map((entry) => `busy:${entry.botId}`), ...room.goals.map((goal) => `${goal.id}:${goal.status}:${goal.turn}`)].join("|");

/** The channel's rows, goal cards and queue, merged with its turns by time. */
export function roomRows(view: CrewView): { key: string; at: number; node: ReactNode }[] {
  const channel = view.channel;
  if (!channel) return [];
  const room = viewRoom(view);
  const watch = { key: "rooms-watch", at: Number.MAX_SAFE_INTEGER, node: <Watch view={view} channelId={channel.id} drawn={room ? signature(room) : ""} /> };
  if (!room) return [watch];
  return [
    ...room.rows.map((row) => ({ key: `room-row-${row.id}`, at: row.at, node: <Row view={view} row={row} /> })),
    ...room.goals.map((goal) => ({ key: `room-goal-${goal.id}`, at: goal.startedAt, node: <GoalCard view={view} goal={goal} /> })),
    ...(room.queue.length ? [{ key: "room-queue", at: Number.MAX_SAFE_INTEGER - 1, node: <div className="crew-room-queue" role="list" aria-label={translate("teams.transcript.queuedMessages")}>
      {room.queue.map((entry, index) => <div role="listitem" key={entry.id}><Queued view={view} channelId={channel.id} entry={entry} position={index + 1} count={room.queue.length}
        {...index === 0 && room.busy[0] ? { busy: botOf(view, room.busy[0].botId)?.name ?? translate("shell.someone") } : {}} /></div>)}</div> }] : []),
    watch,
  ];
}
