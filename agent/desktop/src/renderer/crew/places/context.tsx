import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { CrewPlaces, DesktopEvent } from "../../../shared.js";
import { sidebarPlace, type PlaceChoice } from "./model.js";
import { useT } from "../locales/use-locale.js";

export interface CrewPlaceState {
  /** The open place, or "all" before one is opened. */
  place: PlaceChoice;
  setPlace(id: PlaceChoice): void;
  places: CrewPlaces;
  /** Rereads the places from the host. */
  refresh(): void;
  /** What the sidebar lists: "all" when bots show together, else the open place. */
  shown: PlaceChoice;
  /** The rail is shown (the person can hide it). */
  railShown: boolean;
  setRailShown(shown: boolean): void;
}

const OPEN_KEY = "crew.places.open";
const RAIL_KEY = "crew.places.rail";
const EMPTY: CrewPlaces = { places: [{ id: "private", kind: "private", path: null, name: "Private", color: null }], together: false };

/** The host names the private place "Private"; shown in the window's language unless the person renamed it. */
function withPrivateName(places: CrewPlaces, name: string): CrewPlaces {
  return { ...places, places: places.places.map((entry) => entry.kind === "private" && entry.name === "Private" ? { ...entry, name } : entry) };
}

function stored(key: string): string | null {
  try { return localStorage.getItem(key); } catch { return null; }
}
function store(key: string, value: string) {
  try { localStorage.setItem(key, value); } catch { /* kept for this session only */ }
}

let knownPlaces = 1;
/** How many places the window knows of (the palette hides the rail toggle below two). */
export function placeCount(): number { return knownPlaces; }

export const CrewPlaceContext = createContext<CrewPlaceState | null>(null);

export function useCrewPlace(): CrewPlaceState {
  const state = useContext(CrewPlaceContext);
  if (!state) throw new Error("useCrewPlace is available inside CrewPlaceProvider.");
  return state;
}

/** Loads the places and keeps them current; wrap the Crew window (rail, sidebar and composer) in it. */
export function CrewPlaceProvider({ children }: { children: ReactNode }) {
  const t = useT();
  const [places, setPlaces] = useState<CrewPlaces>(EMPTY);
  const [place, setPlaceState] = useState<PlaceChoice>(() => stored(OPEN_KEY) ?? "all");
  const [railShown, setRailState] = useState(() => stored(RAIL_KEY) !== "hidden");
  const refresh = useCallback(() => {
    void window.desktop.crew.places().then(setPlaces, () => { /* keep the last places */ });
  }, []);
  useEffect(() => {
    refresh();
    const off = window.desktop.onEvent((event: DesktopEvent) => {
      const type = (event as { type: string }).type;
      if (type === "crew-places" && "places" in event) setPlaces((event as unknown as { places: CrewPlaces }).places);
      else if (type === "crew-roster") refresh();
    });
    window.addEventListener("focus", refresh);
    return () => { off(); window.removeEventListener("focus", refresh); };
  }, [refresh]);
  // A place that left the list closes.
  useEffect(() => {
    if (place !== "all" && places !== EMPTY && !places.places.some((entry) => entry.id === place)) setPlaceState("all");
  }, [place, places]);
  knownPlaces = places.places.length;
  const privateName = t("shellui.places.private");
  const value = useMemo<CrewPlaceState>(() => ({
    place, places: withPrivateName(places, privateName), refresh, railShown,
    shown: sidebarPlace(places, place),
    setPlace: (id) => { setPlaceState(id); store(OPEN_KEY, id); },
    setRailShown: (shown) => { setRailState(shown); store(RAIL_KEY, shown ? "shown" : "hidden"); },
  }), [place, places, privateName, refresh, railShown]);
  return <CrewPlaceContext.Provider value={value}>{children}</CrewPlaceContext.Provider>;
}
