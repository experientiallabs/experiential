import { useEffect, useState } from "react";
import { X } from "lucide-react";
import type { PendingPoint } from "../../../main/crew/computer/points.js";
import type { CrewView } from "../slots/types.js";
import { useT } from "../locales/use-locale.js";
import { useCrewFeatureEvent } from "../view.js";
import { COMPUTER, computerApi } from "./state.js";

/** The screen pictures added to the next message (Point and ask > Add to message), each with Remove; they go with the next message sent. */
export function PointChips({ view }: { view: CrewView }) {
  const t = useT();
  const conversationId = view.conversationId;
  const [points, setPoints] = useState<PendingPoint[]>([]);
  const load = () => { if (conversationId) void computerApi.points(conversationId).then(setPoints, () => setPoints([])); else setPoints([]); };
  useEffect(load, [conversationId]);
  useCrewFeatureEvent(COMPUTER, "points", (payload) => { if ((payload as { conversationId?: string }).conversationId === conversationId) load(); });
  if (!conversationId || !points.length) return null;
  const word = (point: PendingPoint) => t(point.kind === "spot" ? "computer.point.spot" : point.kind === "area" ? "computer.point.area" : "computer.point.screen");
  return <div className="screen-point-chips" role="group" aria-label={t("computer.point.chips")}>
    {points.map((point) => <span key={point.id} className="screen-point-chip">
      <span>{word(point)}</span>
      <button type="button" aria-label={t("computer.point.remove", { name: word(point) })} title={t("computer.point.remove", { name: word(point) })}
        onClick={() => void computerApi.removePoint(conversationId, point.id).then(setPoints, (error: Error) => view.report(error.message))}><X size={12} /></button>
    </span>)}
  </div>;
}
