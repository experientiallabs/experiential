import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { BotAvatar } from "../Avatar.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";

const archivedOn = (at: number) => new Date(at).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });

/** Archived bots with Restore and Delete; opened from the sidebar's "+" menu. */
export function ArchivedBots({ close }: { close(): void }) {
  const t = useT();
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
        shell.toast(list.length === 1 ? t("shellui.archived.restoredOne", { name: list[0]!.name }) : t("shellui.archived.restored", { count: list.length }));
      });
    } finally { setBusy(false); }
  }
  return <dialog ref={dialog} className="crew-dialog crew-sb-archived" aria-label={t("shellui.archived.title")} onClose={close}
    onCancel={(event) => { if (busy) event.preventDefault(); }}>
    <form method="dialog">
      <header><h2>{t("shellui.archived.title")}</h2><button type="button" className="icon-button ml-auto" aria-label={t("crew.editor.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      {bots.length ? <ul className="crew-sb-archived-list">
        {bots.map((bot) => <li key={bot.id}>
          <BotAvatar bot={bot} size={32} />
          <span className="crew-row-copy"><strong>{bot.name}</strong><span>{t("shellui.archived.on", { date: archivedOn(bot.archivedAt!) })}</span></span>
          <button type="button" className="button" disabled={busy} aria-label={t("shellui.archived.restoreNamed", { name: bot.name })} onClick={() => void restore([bot])}>{t("shellui.archived.restore")}</button>
          <button type="button" className="button crew-sb-danger" disabled={busy} aria-label={t("shellui.archived.deleteNamed", { name: bot.name })} onClick={() => shell.removeBot(bot)}>{t("shellui.settings.row.delete")}</button>
        </li>)}
      </ul> : <p className="crew-sb-archived-empty">{t("shellui.archived.none")}</p>}
      {bots.length > 0 && <footer>
        <button type="button" className="button primary" disabled={busy} onClick={() => void restore(bots)}>{t("shellui.archived.restoreAll")}</button>
      </footer>}
    </form>
  </dialog>;
}
