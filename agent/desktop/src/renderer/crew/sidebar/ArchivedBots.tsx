import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { BotAvatar } from "../Avatar.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";

const archivedOn = (at: number) => new Date(at).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });

/** Archived bots with Restore and Delete; opened from the sidebar's "+" menu. */
export function ArchivedBots({ close }: { close(): void }) {
  const view = useCrewView();
  const shell = useCrewShell();
  const dialog = useRef<HTMLDialogElement>(null);
  const [busy, setBusy] = useState(false);
  const bots = view.roster.bots.filter((bot) => bot.archivedAt !== null);
  useEffect(() => { dialog.current?.showModal(); }, []);

  async function restore(list: CrewBot[]) {
    setBusy(true);
    try {
      await shell.run(async () => {
        for (const bot of list) await window.desktop.crew.archiveBot(bot.id, false);
        shell.toast(list.length === 1 ? `${list[0]!.name} restored` : `${list.length} bots restored`);
      });
    } finally { setBusy(false); }
  }
  return <dialog ref={dialog} className="crew-dialog crew-sb-archived" aria-label="Archived bots" onClose={close}
    onCancel={(event) => { if (busy) event.preventDefault(); }}>
    <form method="dialog">
      <header><h2>Archived bots</h2><button type="button" className="icon-button ml-auto" aria-label="Close" onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      {bots.length ? <ul className="crew-sb-archived-list">
        {bots.map((bot) => <li key={bot.id}>
          <BotAvatar bot={bot} size={32} />
          <span className="crew-row-copy"><strong>{bot.name}</strong><span>Archived {archivedOn(bot.archivedAt!)}</span></span>
          <button type="button" className="button" disabled={busy} aria-label={`Restore ${bot.name}`} onClick={() => void restore([bot])}>Restore</button>
          <button type="button" className="button crew-sb-danger" disabled={busy} aria-label={`Delete ${bot.name}`} onClick={() => shell.removeBot(bot)}>Delete</button>
        </li>)}
      </ul> : <p className="crew-sb-archived-empty">No archived bots.</p>}
      {bots.length > 0 && <footer>
        <button type="button" className="button primary" disabled={busy} onClick={() => void restore(bots)}>Restore all</button>
      </footer>}
    </form>
  </dialog>;
}
