import { useState } from "react";
import type { CrewBot, CrewChat } from "../../../shared.js";
import { sameChat, useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";

/** The bar under a bulk selection: count, Cancel, Name by content, Archive and Delete (the host confirms deletes). */
export function BulkBar({ bot, chats, cancel, done }: { bot: CrewBot; chats: CrewChat[]; cancel(): void; done(): void }) {
  const shell = useCrewShell();
  const view = useCrewView();
  const [busy, setBusy] = useState<string | null>(null);
  const [outcome, setOutcome] = useState("");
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
  const plural = (n: number) => `${n} ${n === 1 ? "thread" : "threads"}`;
  return <div className="crew-bp-bulk">
    <div className="crew-bp-bulk-bar" role="toolbar" aria-label="Selected threads">
      <span className="crew-bp-bulk-count">{count} selected</span>
      <button type="button" className="crew-bp-chip" onClick={cancel}>Cancel</button>
      <span className="crew-bp-bulk-actions">
        <button type="button" className="button" disabled={!count || !!busy}
          onClick={() => void act("name", () => crew.nameThreads(chats), (n) => `Renamed ${n}`, false)}>{busy === "name" ? "Naming…" : "Name by content"}</button>
        <button type="button" className="button" disabled={!count || !!busy}
          onClick={() => void act("archive", () => crew.archiveThreads(chats), (n) => `Archived ${plural(n)}`, true)}>Archive {count}</button>
        <button type="button" className="button crew-bp-danger" disabled={!count || !!busy}
          onClick={() => void act("delete", () => crew.deleteThreads(chats), (n) => n ? `Deleted ${plural(n)}` : "Nothing was deleted", true)}>Delete {count}</button>
      </span>
    </div>
    <p className="crew-bp-bulk-outcome" role="status">{outcome}</p>
  </div>;
}
