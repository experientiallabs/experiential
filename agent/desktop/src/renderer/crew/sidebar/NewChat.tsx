import { useState, type KeyboardEvent } from "react";
import type { CrewChat } from "../../../shared.js";
import { Popover } from "../../ui/Popover.js";
import type { Rect } from "../../ui/position.js";
import { BotAvatar } from "../Avatar.js";
import { useT } from "../locales/use-locale.js";
import { useCrewView } from "../view.js";

/**
 * New chat: a "To:" field beside the sidebar that finds a bot or channel by name as it is typed; Enter
 * (or a click) opens the first match, arrows move through the list, Escape closes it.
 */
export function NewChatPicker({ anchor, close }: { anchor: Rect; close(): void }) {
  const t = useT();
  const view = useCrewView();
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const hit = (text: string) => words.every((word) => text.toLowerCase().includes(word));
  const rows: Array<{ chat: CrewChat; name: string; note: string; bot?: (typeof view.roster.bots)[number] }> = [
    ...view.roster.bots.filter((bot) => bot.archivedAt === null && hit(`${bot.name} ${bot.role}`)).map((bot) => ({ chat: { kind: "bot" as const, id: bot.id }, name: bot.name, note: bot.role, bot })),
    ...view.roster.channels.filter((channel) => hit(channel.name)).map((channel) => ({ chat: { kind: "channel" as const, id: channel.id }, name: channel.name, note: t("shell2.newChat.channel") })),
  ];
  const at = Math.min(index, Math.max(0, rows.length - 1));
  const open = (row: (typeof rows)[number] | undefined) => { if (!row) return; close(); view.select(row.chat); };
  const key = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") { event.preventDefault(); open(rows[at]); }
    else if (event.key === "ArrowDown" || event.key === "ArrowUp") { event.preventDefault(); if (rows.length) setIndex((at + (event.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length); }
    else if (event.key === "Escape") { event.preventDefault(); close(); }
  };
  return <Popover anchor={anchor} close={close} side="right" label={t("shell2.newChat.title")} width={280} className="crew-new-chat">
    <label className="crew-new-chat-to"><span>{t("shell2.newChat.to")}</span>
      <input autoFocus role="combobox" aria-expanded aria-controls="crew-new-chat-list" aria-activedescendant={rows[at] ? `crew-new-chat-${at}` : undefined}
        aria-label={t("shell2.newChat.to")} placeholder={t("shell2.newChat.placeholder")} value={query} onChange={(event) => { setQuery(event.target.value); setIndex(0); }} onKeyDown={key} />
    </label>
    <div id="crew-new-chat-list" role="listbox" aria-label={t("shell2.newChat.title")} className="crew-new-chat-list">
      {rows.length === 0 ? <p className="crew-new-chat-empty">{t("shell2.newChat.none")}</p> : rows.map((row, position) => <button key={`${row.chat.kind}:${row.chat.id}`} id={`crew-new-chat-${position}`}
        type="button" role="option" aria-selected={position === at} className="crew-new-chat-row" onMouseEnter={() => setIndex(position)} onClick={() => open(row)}>
        {row.bot ? <BotAvatar bot={row.bot} size={20} /> : <span className="crew-new-chat-hash" aria-hidden="true">#</span>}
        <span className="crew-new-chat-name">{row.name}</span>{row.note && <span className="crew-new-chat-note">{row.note}</span>}
      </button>)}
    </div>
  </Popover>;
}
