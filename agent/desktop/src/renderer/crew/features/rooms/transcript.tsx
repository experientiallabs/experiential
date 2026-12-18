import { useEffect, useRef, type ReactNode } from "react";
import type { CrewBot } from "../../../../shared.js";
import { MAX_GOAL_TURNS, type GoalRun, type RoomQueued, type RoomRow, type RoomRunMeta, type RoomState } from "../../../../crew-rooms.js";
import { turnView } from "../../../events.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView, TurnProps } from "../../slots/types.js";
import { goalStatusText, passed, relayed, relayLine } from "./model.js";
import { openThread, reloadChannel, roomsApi, useRoomState, viewRoom } from "./store.js";

const time = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
const botOf = (view: CrewView, id: string | undefined): CrewBot | undefined => view.roster.bots.find((bot) => bot.id === id);

/** The open channel's metadata for one run. */
export function runMeta(props: TurnProps): RoomRunMeta | undefined {
  return viewRoom(props.view)?.runs[props.turn.id];
}

function RelayLine({ view, runId }: { view: CrewView; runId: string }) {
  const meta = useRoomState(view.channel?.id, openThread(view))?.runs[runId];
  if (!relayed(meta)) return null;
  const from = botOf(view, meta!.fromId);
  return <p className="crew-room-line">
    {from && <BotAvatar bot={from} size={16} />}
    <span>{relayLine(meta!, (id) => botOf(view, id)?.name ?? "A bot")}</span>
  </p>;
}

function AfterTurn({ props }: { props: TurnProps }) {
  const meta = useRoomState(props.view.channel?.id, openThread(props.view))?.runs[props.turn.id];
  const view = turnView(props.turn.events);
  const pass = !props.running && passed(view.text);
  const names = (meta?.addressees ?? []).map((id) => botOf(props.view, id)?.name).filter(Boolean);
  const parts: ReactNode[] = [];
  if (pass) parts.push(<span key="pass">{botOf(props.view, meta?.botId)?.name ?? "This bot"} passed</span>);
  if (meta?.routed) parts.push(<span key="routed" title="Who answers was picked by a small model">Picked automatically · {Math.round(meta.routed.probability * 100)}%</span>);
  if (names.length) parts.push(<span key="to">→ {names.join(", ")}</span>);
  if (!parts.length) return null;
  return <p className="crew-room-line crew-room-after">{parts.flatMap((part, index) => index ? [<span key={`dot-${index}`} aria-hidden="true">·</span>, part] : [part])}</p>;
}

export const relayAbove = (props: TurnProps) => props.view.channel ? <RelayLine view={props.view} runId={props.turn.id} /> : null;
export const afterTurn = (props: TurnProps) => props.view.channel ? <AfterTurn props={props} /> : null;

function Row({ view, row }: { view: CrewView; row: RoomRow }) {
  if (row.kind === "message") return <div className="crew-user-bubble">{row.text}</div>;
  const bot = botOf(view, row.botId);
  const channel = view.channel;
  const fresh = row.kind === "context" && channel ? <button type="button" className="crew-room-link" onClick={() => {
    const from = openThread(view) ?? channel.conversationId;
    void roomsApi.continueFresh(channel.id, from).then((made) => { reloadChannel(channel.id); view.select({ kind: "channel", id: channel.id, thread: made.conversationId }); }, (error: Error) => view.report(error.message));
  }}>Continue in a fresh thread</button> : null;
  return <p className="crew-room-line" data-kind={row.kind}>{bot && <BotAvatar bot={bot} size={16} />}<span>{row.text}</span>{fresh}<time>{time.format(row.at)}</time></p>;
}

function Queued({ view, channelId, entry }: { view: CrewView; channelId: string; entry: RoomQueued }) {
  const thread = openThread(view);
  return <div className="crew-room-queued">
    <span className="crew-room-queued-label">Queued</span>
    <span className="min-w-0 flex-1 truncate" title={entry.text}>{entry.text}</span>
    {entry.count > 1 && <span className="text-muted">({entry.count} messages)</span>}
    <button className="crew-room-link" aria-label={`Remove queued message: ${entry.text.slice(0, 40)}`}
      onClick={() => void roomsApi.unqueue(channelId, entry.id, thread).then(() => reloadChannel(channelId), (error: Error) => view.report(error.message))}>Remove</button>
  </div>;
}

export function GoalCard({ view, goal }: { view: CrewView; goal: GoalRun }) {
  const coordinator = botOf(view, goal.coordinatorId);
  return <section className="crew-goal-card" data-status={goal.status} aria-label="Finish together">
    <div className="flex items-baseline gap-2">
      <strong>Finish together</strong>
      <span className="crew-goal-status">{goalStatusText[goal.status]}</span>
      <span className="ml-auto text-[11px] text-muted">Turn {goal.turn} of {goal.max || MAX_GOAL_TURNS}</span>
    </div>
    <p className="crew-goal-text">{goal.goal}</p>
    <p className="text-[11px] text-muted">{coordinator ? `${coordinator.name} coordinates · ` : ""}Started {time.format(goal.startedAt)}{goal.endedAt ? ` · ended ${time.format(goal.endedAt)}` : ""}</p>
    {goal.detail && <p className="mt-1 text-[12px]">{goal.detail}</p>}
  </section>;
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
const signature = (room: RoomState) => [...room.rows.map((row) => row.id), ...room.queue.map((entry) => `${entry.id}:${entry.count}`), ...room.goals.map((goal) => `${goal.id}:${goal.status}:${goal.turn}`)].join("|");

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
    ...(room.queue.length ? [{ key: "room-queue", at: Number.MAX_SAFE_INTEGER - 1, node: <div className="crew-room-queue" role="list" aria-label="Queued messages">
      {room.queue.map((entry) => <div role="listitem" key={entry.id}><Queued view={view} channelId={channel.id} entry={entry} /></div>)}</div> }] : []),
    watch,
  ];
}
