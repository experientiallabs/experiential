import { useCallback, useEffect, useState, type ReactNode } from "react";
import { ChevronRight, Ellipsis, Plus } from "lucide-react";
import type { CrewBot, CrewPlace } from "../../../shared.js";
import { useCrewPlace } from "./context.js";
import { groupByPlace, groupsShown, isMissing } from "./model.js";
import { PlaceMenu, type SheetAnchor } from "./PlaceMenu.js";
import { besideOf, menuOpener } from "./PlacesRail.js";
import { useT } from "../locales/use-locale.js";

const FOLDED_KEY = "crew.places.folded";
function loadFolded(): Set<string> {
  try { return new Set(JSON.parse(localStorage.getItem(FOLDED_KEY) ?? "[]") as string[]); } catch { return new Set(); }
}

/** A place's header in the sidebar's one list: name, bot count, fold, new bot and actions. */
export function PlaceGroupHeader({ place, count, folded, toggle, onNewBot, openMenu }: {
  place: CrewPlace; count: number; folded: boolean; toggle(): void; onNewBot(placeId: string): void; openMenu(at: SheetAnchor): void;
}) {
  const t = useT();
  return <div className="crew-place-head" {...menuOpener(openMenu)}>
    <button type="button" className="crew-place-head-toggle" aria-expanded={!folded} onClick={toggle}
      title={isMissing(place) ? t("shellui.places.missing") : place.path ?? undefined}>
      <ChevronRight size={14} aria-hidden="true" />
      <span className="truncate">{place.name}</span>
      <span className="crew-place-count">{count}</span>
    </button>
    <button type="button" className="crew-place-head-action" aria-label={t("shellui.places.newBotIn", { name: place.name })} title={t("shellui.places.newBotIn", { name: place.name })}
      onClick={() => onNewBot(place.id)}><Plus size={14} /></button>
    <button type="button" className="crew-place-head-action" aria-label={t("shellui.places.actionsFor", { name: place.name })} title={t("shellui.places.actionsFor", { name: place.name })}
      onClick={(event) => openMenu(besideOf(event.currentTarget))}><Ellipsis size={14} /></button>
  </div>;
}

/**
 * The sidebar's bots, grouped under their places when bots show together and there are 2+ places;
 * otherwise `render(bots, null)` once. `render` draws a place's rows the sidebar's usual way.
 */
export function PlaceGroups({ bots, render, onNewBot }: {
  bots: readonly CrewBot[]; render(bots: CrewBot[], place: CrewPlace | null): ReactNode; onNewBot(placeId: string): void;
}) {
  const t = useT();
  const { places } = useCrewPlace();
  const [folded, setFolded] = useState(loadFolded);
  const [menu, setMenu] = useState<{ place: CrewPlace; at: SheetAnchor } | null>(null);
  const closeMenu = useCallback(() => setMenu(null), []);
  useEffect(() => { try { localStorage.setItem(FOLDED_KEY, JSON.stringify([...folded])); } catch { /* this session only */ } }, [folded]);
  if (!groupsShown(places)) return <>{render([...bots], null)}</>;
  const toggle = (id: string) => setFolded((current) => { const next = new Set(current); if (!next.delete(id)) next.add(id); return next; });
  const live = menu && places.places.find((place) => place.id === menu.place.id);
  return <>
    {groupByPlace(bots, places).map(({ place, bots: inPlace }) => <section key={place.id} className="crew-place-group-list" aria-label={place.name}>
      <PlaceGroupHeader place={place} count={inPlace.length} folded={folded.has(place.id)} toggle={() => toggle(place.id)} onNewBot={onNewBot}
        openMenu={(at) => setMenu({ place, at })} />
      {!folded.has(place.id) && (inPlace.length ? render(inPlace, place) : <p className="crew-sb-empty">{t("shellui.places.noBots")}</p>)}
    </section>)}
    {live && menu && <PlaceMenu place={live} at={menu.at} close={closeMenu} />}
  </>;
}
