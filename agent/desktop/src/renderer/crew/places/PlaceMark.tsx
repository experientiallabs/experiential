import { House } from "lucide-react";
import type { CrewPlace } from "../../../shared.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { botsInPlace, placeInitials } from "./model.js";
import { useCrewPlace } from "./context.js";

/** A place's square mark: its initials on its color; the private place shows a house. */
export function PlaceMark({ place, size = 28 }: { place: Pick<CrewPlace, "kind" | "name" | "color"> & { missing?: boolean }; size?: number }) {
  return <span aria-hidden="true" className="crew-place-mark" data-color={place.color ?? undefined} data-missing={place.missing ? "" : undefined}
    style={{ width: size, height: size, fontSize: Math.round(size * 0.4) }}>
    {place.kind === "private" ? <House size={Math.round(size * 0.55)} strokeWidth={1.75} /> : placeInitials(place.name)}
  </span>;
}

export interface PlaceActivity { bots: number; working: number; attention: boolean }

/** How many bots of each place there are and work now, and whether one needs the person. */
export function usePlaceActivity(): (place: CrewPlace) => PlaceActivity {
  const { roster } = useCrewView();
  const shell = useCrewShell();
  const { places } = useCrewPlace();
  return (place) => {
    const bots = botsInPlace(roster.bots.filter((bot) => bot.archivedAt === null), places, place.id);
    let working = 0, attention = false;
    for (const bot of bots) {
      const status = shell.status({ kind: "bot", id: bot.id });
      if (status.working) working += 1;
      if (status.awaitingApproval || status.unread) attention = true;
    }
    return { bots: bots.length, working, attention };
  };
}
