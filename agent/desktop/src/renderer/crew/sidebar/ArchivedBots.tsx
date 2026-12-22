import { useRef, useState } from "react";
import type { CrewBot } from "../../../shared.js";
import { Button, Dialog } from "../../ui/index.js";
import { BotAvatar } from "../Avatar.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";

const archivedOn = (at: number) => new Date(at).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });

/** Archived bots with Restore and Delete; opened from the sidebar's "+" menu. Focus starts on the first Restore. */
export function ArchivedBots({ close }: { close(): void }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const first = useRef<HTMLButtonElement>(null);
  const [busy, setBusy] = useState(false);
  const bots = view.roster.bots.filter((bot) => bot.archivedAt !== null);

  async function restore(list: CrewBot[]) {
    setBusy(true);
    try {
      await shell.run(async () => {
        for (const bot of list) await window.desktop.crew.archiveBot(bot.id, false);
        shell.toast(list.length === 1 ? t("shellui.archived.restoredOne", { name: list[0]!.name }) : t("shellui.archived.restored", { count: list.length }));
      });
    } finally { setBusy(false); }
  }
  // Delete all: one confirmation for every archived bot; each keeps the usual undo window, and one Undo brings them all back.
  async function removeAll(list: CrewBot[]) {
    if (!await view.confirm({ title: t("roster.archived.deleteAllTitle", { count: list.length }), body: t("roster.archived.deleteAllBody"), action: t("roster.archived.deleteAll"), danger: true })) return;
    setBusy(true);
    try {
      await shell.run(async () => {
        const removed: CrewBot[] = [];
        for (const bot of list) if (await window.desktop.crew.removeBot(bot.id)) removed.push(bot);
        if (removed.length) shell.toast(t("roster.archived.deleted", { count: removed.length }), () => shell.run(async () => { for (const bot of removed) await window.desktop.crew.restoreBot(bot.id); }));
      });
    } finally { setBusy(false); }
  }
  return <Dialog title={t("shellui.archived.title")} onClose={() => { if (!busy) close(); }} initialFocus={first} closeLabel={t("crew.editor.close")}
    footer={bots.length > 1 ? <>
      <Button variant="ghost" className="crew-sb-danger" disabled={busy} onClick={() => void removeAll(bots)}>{t("roster.archived.deleteAll")}</Button>
      <Button variant="primary" disabled={busy} onClick={() => void restore(bots)}>{t("shellui.archived.restoreAll")}</Button>
    </> : undefined}>
    {bots.length ? <ul className="crew-sb-archived-list">
      {bots.map((bot, index) => <li key={bot.id}>
        <BotAvatar bot={bot} size={32} />
        <span className="crew-row-copy"><strong>{bot.name}</strong><span>{t("shellui.archived.on", { date: archivedOn(bot.archivedAt!) })}</span></span>
        <Button ref={index === 0 ? first : undefined} size="sm" disabled={busy} aria-label={t("shellui.archived.restoreNamed", { name: bot.name })} onClick={() => void restore([bot])}>{t("shellui.archived.restore")}</Button>
        <Button size="sm" variant="ghost" className="crew-sb-danger" disabled={busy} aria-label={t("shellui.archived.deleteNamed", { name: bot.name })} onClick={() => shell.removeBot(bot)}>{t("shellui.settings.row.delete")}</Button>
      </li>)}
    </ul> : <p className="crew-sb-archived-empty">{t("shellui.archived.none")}</p>}
  </Dialog>;
}
