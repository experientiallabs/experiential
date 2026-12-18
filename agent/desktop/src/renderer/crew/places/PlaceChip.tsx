import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Check } from "lucide-react";
import type { CrewChat, CrewPlace } from "../../../shared.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useCrewPlace } from "./context.js";
import { folderOf, isMissing, placeIdOf, placeOfWorkspace, problemText } from "./model.js";
import { PlaceMark } from "./PlaceMark.js";

/**
 * The composer's place chip: where this conversation works. A conversation keeps its folder, so
 * choosing another place starts a new thread with the bot there. A channel's chip only tells.
 */
export function PlaceChip({ chat }: { chat: CrewChat }) {
  const view = useCrewView();
  const shell = useCrewShell();
  const { places, refresh } = useCrewPlace();
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const conversationId = shell.conversationOf(chat);
  const workspace = view.state.conversations.find((conversation) => conversation.id === conversationId)?.workspace;
  const channel = chat.kind === "channel" ? view.roster.channels.find((entry) => entry.id === chat.id) : undefined;
  const bot = chat.kind === "bot" ? view.roster.bots.find((entry) => entry.id === chat.id) : undefined;
  const current = channel ? places.places.find((place) => place.id === placeIdOf(channel.folder, places)) ?? placeOfWorkspace(workspace, places) : placeOfWorkspace(workspace, places);
  const working = shell.status(chat).working;
  const newThreads = bot ? places.places.find((place) => place.id === placeIdOf(bot.settings.folder, places)) : undefined;

  useEffect(() => {
    if (!open) return;
    menu.current?.querySelector<HTMLElement>("[aria-checked=true], [role=menuitemradio]")?.focus();
    const away = (event: MouseEvent) => { if (!menu.current?.contains(event.target as Node) && !button.current?.contains(event.target as Node)) setOpen(false); };
    window.addEventListener("mousedown", away);
    return () => window.removeEventListener("mousedown", away);
  }, [open]);
  useEffect(() => { if (working) setOpen(false); }, [working]);

  function close() { setOpen(false); button.current?.focus(); }
  async function choose(place: CrewPlace) {
    close();
    if (!bot || place.id === current.id) return;
    try { view.select(await window.desktop.crew.newThread(bot.id, folderOf(place))); refresh(); await view.refresh(); }
    catch (error) { view.report(problemText(error)); }
  }
  function keys(event: KeyboardEvent<HTMLDivElement>) {
    const items = [...menu.current?.querySelectorAll<HTMLElement>("[role^=menuitem]:not(:disabled)") ?? []];
    const index = items.indexOf(document.activeElement as HTMLElement);
    const move = (next: number) => { event.preventDefault(); items[(next + items.length) % items.length]?.focus(); };
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close(); }
    else if (event.key === "ArrowDown") move(index + 1);
    else if (event.key === "ArrowUp") move(index - 1);
    else if (event.key === "Home") move(0);
    else if (event.key === "End") move(items.length - 1);
    else if (event.key === "Tab") setOpen(false);
  }

  const title = channel ? `This channel works in ${current.name}` : working ? "Wait for the current turn to finish" : `Works in ${current.name}`;
  return <div className="crew-place-chip-wrap">
    <button ref={button} type="button" className="crew-place-chip" aria-label="Where this conversation works" title={title}
      aria-haspopup={channel ? undefined : "menu"} aria-expanded={channel ? undefined : open} aria-disabled={!!channel || working || undefined}
      onClick={() => { if (!channel && !working && bot) setOpen(!open); }}>
      <PlaceMark place={{ ...current, missing: isMissing(current) }} size={20} />
    </button>
    {open && bot && <div ref={menu} role="menu" aria-label="Where this conversation works" className="crew-place-chip-menu" onKeyDown={keys}>
      <p className="crew-place-chip-head">Where this conversation works</p>
      {places.places.map((place) => <button key={place.id} type="button" role="menuitemradio" aria-checked={place.id === current.id}
        disabled={isMissing(place)} className="crew-place-item crew-place-row" onClick={() => void choose(place)}>
        <PlaceMark place={{ ...place, missing: isMissing(place) }} size={20} />
        <span className="min-w-0 flex-1 truncate">{place.name}</span>
        {isMissing(place) ? <span className="crew-place-note">Folder not found</span> : place.id === current.id && <Check size={14} aria-hidden="true" />}
      </button>)}
      <hr />
      <div className="crew-place-chip-foot">
        <span className="truncate">New threads: {newThreads?.name ?? "Private"}</span>
        <button type="button" role="menuitem" className="crew-place-link" onClick={() => { setOpen(false); shell.openSettings(bot.id, "folder"); }}>Change</button>
      </div>
    </div>}
  </div>;
}
