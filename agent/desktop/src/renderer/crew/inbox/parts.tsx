import type { CrewChat, CrewInboxItem, ToolDecision } from "../../../shared.js";
import { BotAvatar, ChannelAvatar, type AvatarSize } from "../Avatar.js";
import { shortTime } from "../shell.js";
import type { CrewView } from "../slots/types.js";
import { useCrewView } from "../view.js";
import { itemWords, reasonWord } from "./model.js";
import { inboxActions } from "./store.js";
import { t, useT } from "../locales/use-locale.js";

/** Host errors arrive wrapped by Electron's invoke; show only the message. */
export const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

export function senderName(view: CrewView, item: CrewInboxItem): string {
  const bot = view.roster.bots.find((entry) => entry.id === item.botId);
  if (bot) return bot.name;
  const channel = item.chat.kind === "channel" ? view.roster.channels.find((entry) => entry.id === item.chat.id) : undefined;
  return channel ? `#${channel.name}` : t("shell.someone");
}

/** The conversation's name: a thread's title, else the bot's name or the channel's. */
export function chatTitle(view: CrewView, chat: CrewChat): string {
  if (chat.kind === "channel") return `#${view.roster.channels.find((entry) => entry.id === chat.id)?.name ?? t("shellui.inbox.channel")}`;
  const bot = view.roster.bots.find((entry) => entry.id === chat.id);
  if (chat.thread && chat.thread !== bot?.conversationId) return view.state.conversations.find((entry) => entry.id === chat.thread)?.title || t("shellui.inbox.newConversation");
  return bot?.name ?? t("shell.someone");
}

export function SenderAvatar({ item, size = 32 }: { item: CrewInboxItem; size?: AvatarSize }) {
  const view = useCrewView();
  const bot = view.roster.bots.find((entry) => entry.id === item.botId);
  return bot ? <BotAvatar bot={bot} size={size} /> : <ChannelAvatar size={size} />;
}

/** Decides a tool request; the window's connector list rereads the requests on its own. */
export function decide(view: CrewView, item: CrewInboxItem, decision: ToolDecision): void {
  if (!item.reviewId) return;
  window.desktop.decideTool(item.reviewId, decision).catch((error) => view.report(message(error)));
}

/** Opens the item's conversation in the window. */
export function openInChat(view: CrewView, item: CrewInboxItem): void {
  view.select(item.chat);
  inboxActions.read(item.id, true);
}

/** Above an inbox message: who sent it, its conversation when that is not the sender, and when (N-275). */
export function InboxCaption({ item }: { item: CrewInboxItem }) {
  const t = useT();
  const view = useCrewView();
  const title = chatTitle(view, item.chat);
  const name = senderName(view, item);
  return <div className="crew-inbox-caption">
    <SenderAvatar item={item} size={24} />
    <button type="button" className="crew-inbox-sender" onClick={() => view.select(item.chat)} aria-label={t("shellui.inbox.openNamed", { name: title })}>{title === name ? name : `${name} · ${title}`}</button>
    <span className="crew-inbox-time">{shortTime(item.at)}</span>
  </div>;
}

/** The quick actions a row offers on hover and focus (N-253). */
export function QuickActions({ item, reply }: { item: CrewInboxItem; reply: () => void }) {
  const t = useT();
  const view = useCrewView();
  switch (item.kind) {
    case "asked": return <>
      <button type="button" className="crew-inbox-quick" onClick={reply}>{t("shellui.inbox.reply")}</button>
      <button type="button" className="crew-inbox-quick" onClick={() => inboxActions.done(item.id)}>{t("shellui.common.done")}</button>
    </>;
    case "approval": return <>
      <button type="button" className="crew-inbox-quick" data-primary="" onClick={() => decide(view, item, "allow-once")}>{t("shellui.inbox.approve")}</button>
      <button type="button" className="crew-inbox-quick" onClick={() => decide(view, item, "deny")}>{t("shellui.inbox.decline")}</button>
    </>;
    default: return <>
      <button type="button" className="crew-inbox-quick" onClick={() => openInChat(view, item)}>{t("shellui.inbox.openInChat")}</button>
      {!item.done && <button type="button" className="crew-inbox-quick" onClick={() => inboxActions.done(item.id)}>{t("shellui.common.done")}</button>}
    </>;
  }
}

/** One inbox row: sender, reason, time, conversation and headline; on hover the quick actions take the time's place (N-252). */
export function InboxItemRow({ item, open, reply }: { item: CrewInboxItem; open: () => void; reply: () => void }) {
  const t = useT();
  const view = useCrewView();
  const title = chatTitle(view, item.chat);
  const name = senderName(view, item);
  return <li className="crew-inbox-item" data-item={item.id} data-kind={item.kind} data-waiting={!item.done && item.kind !== "finished" ? "" : undefined} data-unread={!item.read ? "" : undefined}>
    <button type="button" className="crew-inbox-open" onClick={open} aria-label={t("shellui.inbox.rowLabel", { reason: reasonWord(item.kind), headline: itemWords(item).headline, name, title })}>
      <SenderAvatar item={item} />
      <span className="crew-inbox-copy">
        <span className="crew-inbox-meta">{!item.read && <i className="crew-inbox-dot" aria-hidden="true" />}<span className="crew-inbox-name">{name}</span><strong>{reasonWord(item.kind)}</strong><span className="crew-inbox-time">{shortTime(item.at)}</span></span>
        <span className="crew-inbox-headline">{itemWords(item).headline}</span>
        {item.chat.thread || item.chat.kind === "channel" ? <span className="crew-inbox-where">{title}</span> : null}
      </span>
    </button>
    {!item.done && <div className="crew-inbox-actions"><QuickActions item={item} reply={reply} /></div>}
  </li>;
}
