import { useEffect, useMemo, useState } from "react";
import { mentionMatches, mentionQuery, parseMentions, type MentionTarget } from "../../../../crew-mentions.js";
import type { CrewBot, CrewChannel } from "../../../../shared.js";
import { BotAvatar } from "../../Avatar.js";
import type { ComposerAddonProps } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { aliases, channelMembers, isDm, isGoalDraft, toggleGoal } from "./model.js";
import { t as translate, useT } from "../../locales/use-locale.js";

interface Department { id: string; name: string; botIds: string[] }
type Option = MentionTarget & { kind: "bot" | "everyone" | "department"; bot?: CrewBot; detail: string };

/** Departments from the departments feature, when there is one. */
function useDepartments(): Department[] {
  const [list, setList] = useState<Department[]>([]);
  useEffect(() => {
    let current = true;
    void crewFeature<{ list(): Promise<unknown> }>("departments").list().then((value) => {
      if (!current || !Array.isArray(value)) return;
      setList(value.flatMap((entry) => {
        const item = entry as Partial<Department>;
        return typeof item.id === "string" && typeof item.name === "string" && Array.isArray(item.botIds) ? [{ id: item.id, name: item.name, botIds: item.botIds.filter((id) => typeof id === "string") }] : [];
      }));
    }, () => {});
    return () => { current = false; };
  }, []);
  return list;
}

/** Everything a channel message can tag: its members, @everyone and departments with members here. */
export function channelTargets(channel: CrewChannel, bots: readonly CrewBot[], departments: readonly Department[]): Option[] {
  const members = channelMembers(channel, bots);
  const ids = new Set(members.map((bot) => bot.id));
  return [
    ...members.map((bot): Option => ({ kind: "bot", id: bot.id, name: bot.name, aliases: aliases(bot), bot, detail: bot.role || (bot.id === channel.leadId ? translate("crew.profile.lead") : "") })),
    { kind: "everyone", id: "everyone", name: "everyone", aliases: ["all"], botIds: [...ids], detail: translate("teams.rooms.everyoneDetail") },
    ...departments.flatMap((department): Option[] => {
      const here = department.botIds.filter((id) => ids.has(id));
      return here.length ? [{ kind: "department", id: `department:${department.id}`, name: department.name, botIds: here, detail: translate("teams.rooms.departmentDetail", { count: here.length }) }] : [];
    }),
  ];
}

/** The @ menu over the message box: members, @everyone and departments; arrows, Enter or Tab pick, Escape closes. */
export function MentionMenu({ chat, view, input, value, setValue }: ComposerAddonProps) {
  const t = useT();
  const channel = chat.kind === "channel" ? view.roster.channels.find((entry) => entry.id === chat.id) : undefined;
  const departments = useDepartments();
  const [caret, setCaret] = useState(0);
  const [active, setActive] = useState(0);
  const [dismissed, setDismissed] = useState<number | null>(null);
  const targets = useMemo(() => channel ? channelTargets(channel, view.roster.bots, departments) : [], [channel, view.roster.bots, departments]);
  const query = channel ? mentionQuery(value, Math.min(caret, value.length)) : null;
  const options = query && query.start !== dismissed ? mentionMatches(targets, query.query).slice(0, 8) : [];
  const open = options.length > 0;
  useEffect(() => { setActive(0); }, [query?.start, query?.query]);
  useEffect(() => { if (!query) setDismissed(null); }, [query]);

  function pick(option: Option) {
    if (!query) return;
    const end = query.start + 1 + query.query.length;
    const insert = `@${option.name} `;
    const next = `${value.slice(0, query.start)}${insert}${value.slice(end).replace(/^ /, "")}`;
    setValue(next);
    const at = query.start + insert.length;
    requestAnimationFrame(() => { input.current?.setSelectionRange(at, at); setCaret(at); input.current?.focus(); });
  }

  useEffect(() => {
    const field = input.current;
    if (!field) return;
    const track = () => setCaret(field.selectionStart ?? field.value.length);
    const keys = (event: KeyboardEvent) => {
      track();
      if (!open || event.isComposing) return;
      const take = () => { event.preventDefault(); event.stopPropagation(); };
      if (event.key === "ArrowDown") { take(); setActive((index) => (index + 1) % options.length); }
      else if (event.key === "ArrowUp") { take(); setActive((index) => (index - 1 + options.length) % options.length); }
      else if ((event.key === "Enter" && !event.shiftKey) || event.key === "Tab") { take(); pick(options[active] ?? options[0]!); }
      else if (event.key === "Escape") { take(); setDismissed(query?.start ?? null); }
    };
    field.addEventListener("keydown", keys);
    field.addEventListener("keyup", track);
    field.addEventListener("click", track);
    field.addEventListener("input", track);
    return () => { field.removeEventListener("keydown", keys); field.removeEventListener("keyup", track); field.removeEventListener("click", track); field.removeEventListener("input", track); };
  });

  if (!open) return null;
  return <div className="crew-mention-anchor"><div className="crew-mention-menu" role="listbox" aria-label={t("teams.rooms.mentionBot")}>
    {options.map((option, index) => <button type="button" key={option.id} role="option" aria-selected={index === active}
      onMouseDown={(event) => event.preventDefault()} onMouseEnter={() => setActive(index)} onClick={() => pick(option)}>
      {option.bot ? <BotAvatar bot={option.bot} size={24} /> : <span className="crew-mention-group" aria-hidden="true">@</span>}
      <span className="min-w-0 flex-1"><strong>{option.kind === "everyone" ? "@everyone" : option.name}</strong>{option.detail && <span>{option.detail}</span>}</span>
    </button>)}
  </div></div>;
}

/** "Finish together": a draft that starts with /goal runs as a goal the members finish together. */
export function GoalToggle({ chat, view, value, setValue, input }: ComposerAddonProps) {
  const t = useT();
  const channel = chat.kind === "channel" ? view.roster.channels.find((entry) => entry.id === chat.id) : undefined;
  // A bot-to-bot conversation has no goal runs.
  if (!channel || isDm(channel)) return null;
  const on = isGoalDraft(value);
  const toggle = () => { setValue(toggleGoal(value)); requestAnimationFrame(() => input.current?.focus()); };
  if (!on) return <div className="crew-goal-toggle"><button type="button" className="crew-room-link" aria-pressed="false" onClick={toggle}>{t("teams.rooms.finishTogether")}</button></div>;
  const members = channelMembers(channel, view.roster.bots);
  const named = parseMentions(value, members.map((bot) => ({ id: bot.id, name: bot.name, aliases: aliases(bot) }))).botIds[0];
  const coordinator = members.find((bot) => bot.id === named) ?? members.find((bot) => bot.id === channel.leadId);
  const empty = !value.replace(/^\/goal\s*/i, "").trim();
  return <div className="crew-goal-toggle" data-on="">
    <span><strong>{t("teams.rooms.finishTogether")}</strong> · {empty ? t("teams.rooms.goalDescribe", { name: channel.name }) : t("teams.rooms.coordinates", { name: coordinator?.name ?? t("crew.app.theLead") })}</span>
    <button type="button" className="crew-room-link" aria-pressed="true" onClick={toggle}>{t("teams.rooms.turnOff")}</button>
  </div>;
}
