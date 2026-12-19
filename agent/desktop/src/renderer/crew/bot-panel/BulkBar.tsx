import { useState } from "react";
import { MoreHorizontal } from "lucide-react";
import type { CrewBot, CrewChat } from "../../../shared.js";
import { Button, IconButton } from "../../ui/index.js";
import { ChatMenu, type MenuAction } from "../ChatMenu.js";
import { sameChat, useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";

/**
 * The one bar over a bulk selection: count, Archive, Delete, Name by content and Cancel as text
 * buttons, and a menu of ways to pick (all, older than 30 days, archived, clear). The host confirms deletes.
 */
export function BulkBar({ bot, chats, cancel, done, pickers }: { bot: CrewBot; chats: CrewChat[]; cancel(): void; done(): void; pickers: MenuAction[] }) {
  const t = useT();
  const shell = useCrewShell();
  const view = useCrewView();
  const [busy, setBusy] = useState<string | null>(null);
  const [outcome, setOutcome] = useState("");
  const [menu, setMenu] = useState<{ left: number; top: number; right: number; bottom: number } | null>(null);
  const count = chats.length;
  const crew = window.desktop.crew;

  async function act(label: string, action: () => Promise<number>, said: (n: number) => string, leaves: boolean) {
    setBusy(label); setOutcome("");
    try {
      await shell.run(async () => {
        const changed = await action();
        setOutcome(said(changed));
        if (!leaves || changed === 0) return;
        if (chats.some((chat) => sameChat(chat, view.selected))) view.select({ kind: "bot", id: bot.id });
        done();
      });
    } finally { setBusy(null); }
  }
  const off = !count || !!busy;
  return <div className="crew-bp-bulk">
    <div className="crew-bp-bulk-bar" role="toolbar" aria-label={t("shellui.bulk.label")}>
      <span className="crew-bp-bulk-count">{t("shellui.bulk.selected", { count })}</span>
      <Button size="sm" variant="ghost" disabled={off}
        onClick={() => void act("archive", () => crew.archiveThreads(chats), (n) => t("shellui.bulk.archived", { count: n }), true)}>{t("shellui.settings.row.archive")}</Button>
      <Button size="sm" variant="ghost" className="crew-bp-danger" disabled={off}
        onClick={() => void act("delete", () => crew.deleteThreads(chats), (n) => n ? t("shellui.bulk.deleted", { count: n }) : t("shellui.bulk.nothingDeleted"), true)}>{t("shellui.settings.row.delete")}</Button>
      <Button size="sm" variant="ghost" disabled={off}
        onClick={() => void act("name", () => crew.nameThreads(chats), (n) => t("shellui.bulk.renamed", { count: n }), false)}>{busy === "name" ? t("shellui.bulk.naming") : t("shellui.bulk.name")}</Button>
      <span className="crew-bp-bulk-actions">
        <IconButton size={24} label={t("shellui.threads.pick")} icon={<MoreHorizontal size={14} />} aria-haspopup="menu" aria-expanded={!!menu}
          onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu(menu ? null : { left: box.left, top: box.top, right: box.right, bottom: box.bottom }); }} />
        <Button size="sm" variant="ghost" onClick={cancel}>{t("common.cancel")}</Button>
      </span>
    </div>
    {menu && <ChatMenu label={t("shellui.threads.pick")} at={menu} align="end" actions={pickers} close={() => setMenu(null)} />}
    {outcome && <p className="crew-bp-bulk-outcome" role="status">{outcome}</p>}
  </div>;
}
