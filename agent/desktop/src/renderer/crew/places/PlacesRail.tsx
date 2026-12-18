import { useCallback, useState, type KeyboardEvent, type MouseEvent } from "react";
import { Ellipsis, PanelLeftClose, PanelLeftOpen, Plus } from "lucide-react";
import type { CrewPlace } from "../../../shared.js";
import { AddPlace } from "./AddPlace.js";
import { useCrewPlace } from "./context.js";
import { isMissing, matchingPlaces, placeLabel, placeStatus, shownPlaces } from "./model.js";
import { PlaceMenu, Sheet, type SheetAnchor } from "./PlaceMenu.js";
import { PlaceMark, usePlaceActivity } from "./PlaceMark.js";

/** Where a sheet for a rail control opens: to its right, level with it. */
export function besideOf(element: Element): SheetAnchor {
  const rect = element.getBoundingClientRect();
  return { x: rect.right + 8, y: rect.top };
}

/** Opens a place's menu from a right click or the menu key (Shift+F10) on its control. */
export function menuOpener(open: (at: SheetAnchor) => void) {
  return {
    onContextMenu(event: MouseEvent) { event.preventDefault(); open({ x: event.clientX, y: event.clientY }); },
    onKeyDown(event: KeyboardEvent) {
      if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) { event.preventDefault(); open(besideOf(event.currentTarget)); }
    },
  };
}

function MorePlaces({ at, close, open }: { at: SheetAnchor; close: () => void; open: (place: CrewPlace) => void }) {
  const { places, place: current } = useCrewPlace();
  const activity = usePlaceActivity();
  const [query, setQuery] = useState("");
  const found = matchingPlaces(places.places, query);
  return <Sheet label="All places" at={at} close={close}>
    <input className="crew-place-find" type="search" aria-label="Find a place" placeholder="Find a place" value={query}
      onChange={(event) => setQuery(event.target.value)}
      onKeyDown={(event) => { if (event.key === "Enter" && found[0]) { event.preventDefault(); open(found[0]); } }} />
    <div className="crew-place-list">
      {found.length ? found.map((place) => {
        const state = activity(place);
        return <button key={place.id} type="button" className="crew-place-item crew-place-row" aria-current={place.id === current ? "page" : undefined} onClick={() => open(place)}>
          <PlaceMark place={{ ...place, missing: isMissing(place) }} size={24} />
          <span className="min-w-0 flex-1 truncate">{place.name}</span>
          <span className="crew-place-note">{placeStatus(place, state.working, state.attention)}</span>
        </button>;
      }) : <p className="crew-place-empty">Nothing matches.</p>}
    </div>
  </Sheet>;
}

/**
 * The places rail: one tile per place at the window's left edge. A tile opens its place's bots in
 * the sidebar (the open tile again shows every place); right click or the menu key opens its menu.
 */
export function PlacesRail() {
  const { places, place: open, setPlace, railShown } = useCrewPlace();
  const activity = usePlaceActivity();
  const [menu, setMenu] = useState<{ place: CrewPlace; at: SheetAnchor } | null>(null);
  const [more, setMore] = useState<SheetAnchor | null>(null);
  const [adding, setAdding] = useState(false);
  const closeMenu = useCallback(() => setMenu(null), []);
  const closeMore = useCallback(() => setMore(null), []);
  if (!railShown) return null;
  const { shown, more: hasMore } = shownPlaces(places.places, open);
  const choose = (place: CrewPlace) => setPlace(place.id === open ? "all" : place.id);
  const live = menu && places.places.find((place) => place.id === menu.place.id);

  return <nav aria-label="Places" className="crew-places-rail">
    {shown.map((place) => {
      const state = activity(place);
      const missing = isMissing(place);
      return <div key={place.id} className="crew-place-tile-wrap" data-current={place.id === open ? "" : undefined}>
        <button type="button" className="crew-place-tile" aria-label={place.name} aria-current={place.id === open ? "page" : undefined}
          title={placeLabel(place, state.working, state.attention)} onClick={() => choose(place)}
          {...menuOpener((at) => setMenu({ place, at }))}>
          <PlaceMark place={{ ...place, missing }} />
          {state.attention && <span className="crew-place-dot" />}
        </button>
      </div>;
    })}
    {hasMore && <button type="button" className="crew-place-tile crew-place-ghost" aria-label={`Show all ${places.places.length}`} title={`Show all ${places.places.length}`}
      onClick={(event) => setMore(besideOf(event.currentTarget))}><Ellipsis size={16} /></button>}
    <button type="button" className="crew-place-tile crew-place-ghost" aria-label="Add a place for your bots" title="Add a place for your bots"
      onClick={() => setAdding(true)}><Plus size={16} /></button>
    {live && menu && <PlaceMenu place={live} at={menu.at} close={closeMenu} />}
    {more && <MorePlaces at={more} close={closeMore} open={(place) => { setPlace(place.id); setMore(null); }} />}
    {adding && <AddPlace close={() => setAdding(false)} added={(place) => setPlace(place.id)} />}
  </nav>;
}

/** Shows or hides the rail; for the sidebar's top row. */
export function PlacesToggle() {
  const { railShown, setRailShown } = useCrewPlace();
  const label = railShown ? "Hide your places" : "Show your places";
  return <button type="button" className="icon-button" aria-label={label} title={label} aria-pressed={railShown} onClick={() => setRailShown(!railShown)}>
    {railShown ? <PanelLeftClose size={16} /> : <PanelLeftOpen size={16} />}
  </button>;
}
