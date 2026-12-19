import { useState, type DragEvent } from "react";
import type { CrewBot } from "../../../shared.js";
import { BotAvatar, avatarState } from "../Avatar.js";
import { sameChat, useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { dragging, endDrag, startDrag } from "./drag.js";
import { useT } from "../locales/use-locale.js";

/** Pinned bots as a row of faces. A bot row dropped here is pinned; a face dropped on the list is unpinned. */
export function PinnedTiles({ bots, dropping }: { bots: CrewBot[]; dropping: boolean }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const [over, setOver] = useState(false);
  if (!bots.length && !dropping) return null;
  const accepts = () => { const source = dragging(); return source?.kind === "bot" && source.from === "row" && !bots.some((bot) => bot.id === source.id); };
  function land(event: DragEvent) {
    const source = dragging();
    setOver(false);
    if (!source || !accepts()) return;
    event.preventDefault();
    void shell.run(() => window.desktop.crew.setFlags({ kind: "bot", id: source.id }, { pinned: true }));
  }
  return <div className="crew-sb-tiles" role="group" aria-label={t("shellui.pinned.label")} data-over={over ? "" : undefined}
    onDragOver={(event) => { if (accepts()) { event.preventDefault(); setOver(true); } }} onDragLeave={() => setOver(false)} onDrop={land}>
    {bots.map((bot) => {
      const chat = { kind: "bot" as const, id: bot.id };
      return <button key={bot.id} className="crew-sb-tile" aria-label={t("shellui.pinned.named", { name: bot.name })} aria-current={sameChat(view.selected, chat) ? "page" : undefined}
        draggable onDragStart={(event) => startDrag(event, { kind: "bot", id: bot.id, from: "tile" })} onDragEnd={endDrag} onClick={() => view.select(chat)}>
        <BotAvatar bot={bot} size={36} state={avatarState(shell.status(chat))} />
        <span className="crew-sb-tile-name" aria-hidden="true">{bot.name}</span>
      </button>;
    })}
    {!bots.length && <span className="crew-sb-tiles-hint">{t("shellui.pinned.drop")}</span>}
  </div>;
}
