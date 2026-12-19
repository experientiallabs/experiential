import { Fragment, useEffect, useRef } from "react";
import { ArrowLeft } from "lucide-react";
import { Button } from "../../ui/index.js";
import { BotAvatar, ChannelAvatar } from "../Avatar.js";
import { useT } from "../locales/use-locale.js";
import { profileTabs } from "../slots/profile-tabs.js";
import type { CrewView, ProfileTab, ProfileTabProps } from "../slots/types.js";
import { closeWorkView, openWorkView, useWorkView } from "./store.js";
import { useChatArea } from "./WorkspacePage.js";

/**
 * Opens a work view (Board, Automations, Data, Pages, ...) for one bot or channel: the feature's own
 * filtered page where it has one, else its page drawn on the Workspace.
 */
export function openWorkFor(entry: ProfileTab, props: ProfileTabProps): void {
  if (entry.openWork) entry.openWork(props);
  else openWorkView(entry.id, props.chat);
}

/** A work feature's page for one bot or channel, over the chat area like the Workspace. */
export function WorkView({ view }: { view: CrewView }) {
  const t = useT();
  const open = useWorkView();
  const area = useChatArea();
  const page = useRef<HTMLElement>(null);
  const selected = useRef(view.selected);
  // Opening another chat (a sidebar row, the palette) leaves the page.
  useEffect(() => { if (view.selected !== selected.current) { selected.current = view.selected; closeWorkView(); } }, [view.selected]);
  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || document.querySelector("dialog[open], [data-ui-menu]")) return;
      event.preventDefault(); closeWorkView();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);
  useEffect(() => { if (open && area) page.current?.querySelector<HTMLElement>(".crew-workspace-head button")?.focus(); }, [open?.id, area !== null]);
  if (!open || !area) return null;
  const entry = profileTabs.entries().find((candidate) => candidate.id === open.id);
  const bot = open.chat.kind === "bot" ? view.roster.bots.find((candidate) => candidate.id === open.chat.id) : undefined;
  const channel = open.chat.kind === "channel" ? view.roster.channels.find((candidate) => candidate.id === open.chat.id) : undefined;
  if (!entry || (!bot && !channel)) return null;
  const name = bot?.name ?? channel!.name;
  return <section ref={page} className="crew-workspace" aria-label={t("shellui.work.pageLabel", { page: entry.label, name })} style={area}>
    <header className="crew-workspace-head">
      <Button size="sm" icon={<ArrowLeft size={14} className="rtl:-scale-x-100" />} onClick={closeWorkView}>{t("teams.board.backToChat")}</Button>
      <h1>{entry.label}</h1>
      <span className="crew-work-for">{bot ? <BotAvatar bot={bot} size={20} /> : <ChannelAvatar size={20} />}<span className="truncate">{name}</span></span>
    </header>
    <div className="crew-work-body">
      <Fragment key={`${open.id}:${open.chat.kind}:${open.chat.id}`}>{entry.render({ chat: open.chat, bot, channel, view })}</Fragment>
    </div>
  </section>;
}
