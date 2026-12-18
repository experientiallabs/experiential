import { useEffect, useLayoutEffect, useState, type RefObject } from "react";
import { ChevronDown } from "lucide-react";
import { DEPARTMENTS_FEATURE, type Department, type HandOff } from "../../../../crew-departments.js";
import type { CrewBot } from "../../../../shared.js";
import { delegations } from "../../crew-events.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { t as translate, useT } from "../../locales/use-locale.js";
import { api, setMap } from "./store.js";

/** Who handed work to whom: a hand-off, or a channel lead's delegation running now. */
export interface MapEdge { key: string; fromId: string; toId: string; state: "working" | "done" | "failed"; at: number; task: string }
/** Hand-offs older than this are not drawn. */
const RECENT_MS = 24 * 3_600_000;
const time = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });

/** The edges to draw: the latest hand-off per pair (recent ones only) and the open channel's running delegations. */
export function mapEdges(handOffs: readonly HandOff[], view: Pick<CrewView, "channel" | "turns" | "state" | "roster">, now = Date.now()): MapEdge[] {
  const latest = new Map<string, MapEdge>();
  for (const entry of handOffs) {
    if (entry.state !== "working" && now - (entry.endedAt ?? entry.at) > RECENT_MS) continue;
    latest.set(`${entry.fromId}>${entry.toId}`, { key: entry.id, fromId: entry.fromId, toId: entry.toId, state: entry.state, at: entry.at, task: entry.task });
  }
  const channel = view.channel;
  if (channel) {
    const running = new Set(view.state.active.filter((run) => run.conversationId === channel.conversationId).map((run) => run.runId));
    for (const turn of view.turns.filter((entry) => running.has(entry.id))) {
      for (const item of delegations(turn.events)) {
        const to = view.roster.bots.find((bot) => bot.name.toLowerCase() === item.agent.toLowerCase() || bot.name.toLowerCase().replace(/[^a-z0-9]+/g, "-") === item.agent.toLowerCase());
        if (to && to.id !== channel.leadId) latest.set(`${channel.leadId}>${to.id}`, { key: `${turn.id}-${item.callId}-${to.id}`, fromId: channel.leadId, toId: to.id, state: item.status, at: turn.events[0]?.ts ?? now, task: item.task });
      }
    }
  }
  return [...latest.values()].sort((a, b) => b.at - a.at);
}

/** The hand-off log, reloaded whenever the host records a change. */
export function useHandOffs(): HandOff[] {
  const [list, setList] = useState<HandOff[]>([]);
  const load = () => void api.handOffs().then(setList, () => {});
  useEffect(load, []);
  useCrewFeatureEvent(DEPARTMENTS_FEATURE, "handoffs", load);
  return list;
}

type Point = { x: number; y: number };
/** Lines between bot cards, in the plane's own coordinates, so they pan and zoom with it. */
export function EdgeLines({ edges, plane, zoom, list, revision }: { edges: MapEdge[]; plane: RefObject<HTMLDivElement | null>; zoom: number; list: Department[]; revision: unknown }) {
  const t = useT();
  const [centers, setCenters] = useState<Record<string, Point & { h: number; w: number }>>({});
  useLayoutEffect(() => {
    const root = plane.current;
    if (!root) return;
    const box = root.getBoundingClientRect();
    const next: Record<string, Point & { h: number; w: number }> = {};
    for (const node of root.querySelectorAll<HTMLElement>("[data-bot-id]")) {
      const rect = node.getBoundingClientRect();
      next[node.dataset.botId!] = { x: (rect.left - box.left + rect.width / 2) / zoom, y: (rect.top - box.top + rect.height / 2) / zoom, h: rect.height / zoom / 2, w: rect.width / zoom / 2 };
    }
    setCenters((current) => JSON.stringify(current) === JSON.stringify(next) ? current : next);
  }, [plane, zoom, revision, edges]);
  const home = (id: string) => list.find((entry) => entry.botIds.includes(id));
  return <svg className="crew-map-lines" aria-hidden="true">
    {edges.map((edge) => {
      const a = centers[edge.fromId], b = centers[edge.toId];
      if (!a || !b) return null;
      // Side by side: leave and enter through the facing sides; stacked: through the facing top and bottom.
      const across = Math.abs(b.x - a.x) > a.w + b.w;
      const right = b.x > a.x, down = b.y > a.y;
      const start = across ? { x: a.x + (right ? a.w : -a.w), y: a.y } : { x: a.x, y: a.y + (down ? a.h : -a.h) };
      const end = across ? { x: b.x + (right ? -b.w : b.w), y: b.y } : { x: b.x, y: b.y + (down ? -b.h : b.h) };
      const midX = (start.x + end.x) / 2, mid = (start.y + end.y) / 2;
      const path = across ? `M ${start.x} ${start.y} C ${midX} ${start.y}, ${midX} ${end.y}, ${end.x} ${end.y}` : `M ${start.x} ${start.y} C ${start.x} ${mid}, ${end.x} ${mid}, ${end.x} ${end.y}`;
      const working = edge.state === "working" ? t("run.running") : "";
      const cross = home(edge.fromId)?.id !== home(edge.toId)?.id;
      // A label that does not fit between the cards is left out; the footer lists every hand-off.
      const label = working && cross ? t("teams.map.crossLabel", { from: home(edge.fromId)?.name ?? t("teams.map.general"), to: home(edge.toId)?.name ?? t("teams.map.general"), state: working }) : working;
      return <g key={edge.key} data-state={edge.state}>
        <path className="crew-map-line" data-state={edge.state} d={path} />
        {label && (!across || Math.abs(end.x - start.x) > label.length * 6.5 + 16) && <text className="crew-map-line-label" x={midX} y={across ? Math.min(start.y, end.y) - 10 : mid - 6} textAnchor="middle">
          {label}</text>}
      </g>;
    })}
  </svg>;
}

const stateWord = (state: MapEdge["state"]) => state === "working" ? translate("run.running") : state === "done" ? translate("run.complete") : translate("teams.map.failed");

/** "Who hands work to whom": the latest edges, newest first; a row opens the receiving bot's chat. */
export function HandOffFooter({ edges, bots, view }: { edges: MapEdge[]; bots: readonly CrewBot[]; view: CrewView }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  if (!edges.length) return null;
  const name = (id: string) => bots.find((bot) => bot.id === id)?.name ?? t("shell.someone");
  return <section className="crew-map-flows" aria-label={t("teams.map.flows")}>
    <button type="button" className="crew-map-flows-head" aria-expanded={open} onClick={() => setOpen(!open)}>
      {t("teams.map.flowsCount", { count: edges.length })}<ChevronDown size={13} className={open ? "rotate-180" : ""} aria-hidden="true" />
    </button>
    {open && <ul>
      {edges.slice(0, 12).map((edge) => <li key={edge.key}>
        <button type="button" onClick={() => { view.select({ kind: "bot", id: edge.toId }); setMap(false); }} title={edge.task}>
          <span className="min-w-0 flex-1 truncate"><strong>{name(edge.fromId)} → {name(edge.toId)}</strong> {edge.task}</span>
          <span className="crew-map-flow-state" data-state={edge.state}>{edge.state === "working" ? stateWord("working") : t("teams.map.stateAt", { state: stateWord(edge.state), time: time.format(edge.at) })}</span>
        </button>
      </li>)}
    </ul>}
  </section>;
}
