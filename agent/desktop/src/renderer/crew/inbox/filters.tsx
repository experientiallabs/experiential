import { Button, Select } from "../../ui/index.js";
import type { CrewInboxItem, CrewRoster } from "../../../shared.js";
import { t, useT } from "../locales/use-locale.js";

/** The Inbox filter bar's choice: one bot or channel (`bot:<id>`, `channel:<id>`), and a status. Empty is everything. */
export interface InboxFilter { who: string; status: "" | "needs" | "working" | "waiting" }
export const NO_FILTER: InboxFilter = { who: "", status: "" };

/** Whether an item passes the filter: its bot or channel, and only things that need the person under a status of work. */
export function itemPasses(item: CrewInboxItem, filter: InboxFilter): boolean {
  if (filter.who && filter.who !== `${item.chat.kind}:${item.chat.id}` && !(filter.who === `bot:${item.botId}` && item.chat.kind === "bot")) return false;
  return filter.status === "" || filter.status === "needs";
}

/** The Inbox's headline: how many things wait on the person, or all clear. */
export function headline(waiting: number): string {
  return waiting ? t("roster.inbox.needs", { count: waiting }) : t("roster.inbox.clear");
}

/** Who and what to show: a bot or channel, and a status; Clear filters puts both back. */
export function FilterBar({ roster, filter, change }: { roster: CrewRoster; filter: InboxFilter; change(filter: InboxFilter): void }) {
  const t = useT();
  const who = [{ value: "", label: t("roster.inbox.everyone") },
    ...roster.bots.filter((bot) => bot.archivedAt === null).map((bot) => ({ value: `bot:${bot.id}`, label: bot.name })),
    ...roster.channels.map((channel) => ({ value: `channel:${channel.id}`, label: `#${channel.name}` }))];
  const statuses = [{ value: "" as const, label: t("roster.inbox.anyStatus") }, { value: "needs" as const, label: t("roster.inbox.needsYou") },
    { value: "working" as const, label: t("shellui.inbox.status.working") }, { value: "waiting" as const, label: t("shellui.inbox.status.waiting") }];
  return <div className="crew-inbox-filters" role="group" aria-label={t("roster.inbox.filters")}>
    <Select<string> label={t("roster.inbox.who")} value={filter.who} options={who} onChange={(value) => change({ ...filter, who: value })} />
    <Select<InboxFilter["status"]> label={t("roster.inbox.status")} value={filter.status} options={statuses} onChange={(status) => change({ ...filter, status })} />
    {(filter.who || filter.status) && <Button size="sm" variant="ghost" onClick={() => change(NO_FILTER)}>{t("roster.inbox.clearFilters")}</Button>}
  </div>;
}
