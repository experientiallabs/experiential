import { Fragment, useEffect, useRef } from "react";
import { useT } from "../locales/use-locale.js";
import { BotAvatar, ChannelAvatar } from "../Avatar.js";
import { profileTabs } from "../slots/profile-tabs.js";
import type { CrewView, ProfileTab, ProfileTabProps } from "../slots/types.js";
import { PageShell } from "./PageShell.js";
import { closeWorkView, openWorkView, useWorkView } from "./store.js";

/**
 * Opens a work view (Board, Automations, Data, Pages, ...) for one bot or channel: the feature's own
 * filtered page where it has one, else its page drawn in the Workspace frame.
 */
export function openWorkFor(entry: ProfileTab, props: ProfileTabProps): void {
  if (entry.openWork) entry.openWork(props);
  else openWorkView(entry.id, props.chat);
}

/** A work feature's page for one bot or channel, in the Workspace frame. */
export function WorkView({ view }: { view: CrewView }) {
  const t = useT();
  const open = useWorkView();
  const selected = useRef(view.selected);
  // Opening another chat (a sidebar row, the palette) leaves the page.
  useEffect(() => { if (view.selected !== selected.current) { selected.current = view.selected; closeWorkView(); } }, [view.selected]);
  if (!open) return null;
  const entry = profileTabs.entries().find((candidate) => candidate.id === open.id);
  const bot = open.chat.kind === "bot" ? view.roster.bots.find((candidate) => candidate.id === open.chat.id) : undefined;
  const channel = open.chat.kind === "channel" ? view.roster.channels.find((candidate) => candidate.id === open.chat.id) : undefined;
  if (!entry || (!bot && !channel)) return null;
  const name = bot?.name ?? channel!.name;
  return <PageShell key={`${open.id}:${open.chat.kind}:${open.chat.id}`} title={entry.label} label={t("shellui.work.pageLabel", { page: entry.label, name })} inWorkspace={false} close={closeWorkView} bodyClassName="crew-work-body"
    titleNote={<>{bot ? <BotAvatar bot={bot} size={20} /> : <ChannelAvatar size={20} />}<span className="truncate">{name}</span></>}>
    <Fragment>{entry.render({ chat: open.chat, bot, channel, view })}</Fragment>
  </PageShell>;
}
