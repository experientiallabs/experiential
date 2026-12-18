import { useMemo, useRef, useState } from "react";
import { ArrowUp, Users } from "lucide-react";
import { IconButton } from "../../../ui/index.js";
import { crewAgentName, type CrewBot } from "../../../../shared.js";
import type { Department } from "../../../../crew-departments.js";
import { mentionMatches, mentionQuery, parseMentions, type MentionTarget } from "../../../../crew-mentions.js";
import { BotAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import { api, message } from "./store.js";

type Target = MentionTarget & { bot?: CrewBot; department?: Department };
const EVERYONE: Target = { id: "everyone", name: "everyone" };

/** Which bots a map message reaches: tagged bots, departments' bots, or every visible bot for @everyone. */
export function mapRecipients(text: string, bots: readonly CrewBot[], departments: readonly Department[]): string[] {
  const targets: MentionTarget[] = [...bots.map((bot) => ({ id: bot.id, name: bot.name, aliases: [crewAgentName(bot)] })),
    ...departments.map((entry) => ({ id: entry.id, name: entry.name, botIds: entry.botIds }))];
  const found = parseMentions(text, targets);
  const everyone = found.everyone ? bots.filter((bot) => !bot.hidden).map((bot) => bot.id) : [];
  return [...new Set([...found.botIds, ...everyone])];
}

/** The team map's message box: tag bots, a department or @everyone; each tagged bot gets it in its own chat. */
export function MapComposer({ bots, departments, tagged, sent, report }: {
  bots: CrewBot[]; departments: Department[]; tagged: (ids: string[]) => void; sent: (ids: string[]) => void; report: (problem: string) => void;
}) {
  const t = useT();
  const [text, setText] = useState("");
  const [caret, setCaret] = useState(0);
  const [active, setActive] = useState(0);
  const [dismissed, setDismissed] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const recipients = useMemo(() => mapRecipients(text, bots, departments), [text, bots, departments]);
  const targets: Target[] = useMemo(() => [...bots.filter((bot) => !bot.hidden).map((bot) => ({ id: bot.id, name: bot.name, aliases: [crewAgentName(bot)], bot })),
    ...departments.map((entry) => ({ id: entry.id, name: entry.name, botIds: entry.botIds, department: entry })), EVERYONE], [bots, departments]);
  const query = mentionQuery(text, caret);
  const options = query && dismissed !== query.start ? mentionMatches(targets, query.query).slice(0, 8) : [];
  const names = recipients.map((id) => bots.find((bot) => bot.id === id)?.name).filter(Boolean);

  function change(value: string, at: number) {
    setText(value); setCaret(at); setActive(0); setDismissed(null);
    tagged(mapRecipients(value, bots, departments));
  }
  function pick(target: Target) {
    if (!query) return;
    const value = `${text.slice(0, query.start)}@${target.name} ${text.slice(caret)}`;
    const at = query.start + target.name.length + 2;
    change(value, at);
    requestAnimationFrame(() => { input.current?.focus(); input.current?.setSelectionRange(at, at); });
  }
  async function send() {
    if (!text.trim() || !recipients.length || busy) return;
    setBusy(true);
    try {
      await api.send(recipients, text);
      sent(recipients);
      change("", 0);
    } catch (error) { report(message(error)); } finally { setBusy(false); }
  }
  return <form className="crew-map-composer" onSubmit={(event) => { event.preventDefault(); void send(); }}>
    {options.length > 0 && <div className="crew-map-mentions" role="listbox" aria-label={t("teams.map.mention")}>
      {options.map((option, index) => <button key={option.id} type="button" role="option" aria-selected={index === active}
        onMouseDown={(event) => event.preventDefault()} onClick={() => pick(option)} onMouseEnter={() => setActive(index)}>
        {option.bot ? <BotAvatar bot={option.bot} size={24} /> : <span className="crew-mention-group" aria-hidden="true">{option.department ? <Users size={14} /> : "@"}</span>}
        <span className="min-w-0 flex-1 truncate"><strong>{option.bot ? option.name : option.department ? option.name : "@everyone"}</strong>
          <span>{option.bot ? option.bot.role : option.department ? t("crew.profile.botCount", { count: option.department.botIds.length }) : t("teams.map.everyBot")}</span></span>
      </button>)}
    </div>}
    <div className="crew-map-box">
      <textarea ref={input} rows={1} aria-label={t("teams.map.message")} value={text} placeholder={t("teams.map.placeholder")}
        onChange={(event) => change(event.target.value, event.target.selectionStart)}
        onSelect={(event) => setCaret(event.currentTarget.selectionStart)}
        onKeyDown={(event) => {
          if (options.length) {
            if (event.key === "ArrowDown" || event.key === "ArrowUp") { event.preventDefault(); setActive((active + (event.key === "ArrowDown" ? 1 : -1) + options.length) % options.length); return; }
            if (event.key === "Enter" || event.key === "Tab") { event.preventDefault(); pick(options[active]!); return; }
            if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setDismissed(query!.start); return; }
          }
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void send(); }
        }} />
      <IconButton type="submit" size={32} label={t("teams.map.send")} className="crew-map-send" icon={<ArrowUp size={16} strokeWidth={2.2} />} disabled={!text.trim() || !recipients.length || busy} />
    </div>
    <p className="crew-map-summary" role="status" hidden={options.length > 0}>{!text.trim() ? "" : !recipients.length ? t("teams.map.tagHint")
      : recipients.length === 1 ? t("teams.map.goesToOne", { name: names[0] ?? "" }) : t("teams.map.goesToMany", { count: recipients.length })}</p>
  </form>;
}
