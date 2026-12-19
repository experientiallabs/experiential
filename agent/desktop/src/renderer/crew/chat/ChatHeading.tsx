import { useMemo, useState } from "react";
import { Braces, ChevronDown, ListTree, Copy, Download, Eraser, Pencil, Pin, PinOff, Search, Settings2, SquarePlus, Users, Coins } from "lucide-react";
import { messageKey } from "../../../crew-chat-branches.js";
import type { CrewBot, CrewChannel, Turn } from "../../../shared.js";
import { BotAvatar, ChannelAvatar, avatarState } from "../Avatar.js";
import { creditsFromUsd, creditsLabel, Menu, MOD, useMenu, useUiText, type MenuEntry } from "../../ui/index.js";
import { useCrewView } from "../view.js";
import { chatHeadingItems } from "../slots/chat-menu.js";
import { delegations } from "../crew-events.js";
import { Inspector } from "./Inspector.js";
import { openActivityPanel } from "./activity/panel-model.js";
import { promptOf, replyText } from "./message-model.js";
import { requestChat } from "./commands-bus.js";
import { chatApi, problemText, useConversation } from "./useConversation.js";
import { useT } from "../locales/use-locale.js";

/**
 * The chat's part of the window header: the bot or channel (click for its menu, double-click a bot
 * to rename it), the pinned message, teammates at work, Stop, and the model it answers on.
 */
export function ChatHeading({ bot, channel, turns, editProfile }: {
  bot?: CrewBot; channel?: CrewChannel; turns: Turn[]; editProfile(): void;
}) {
  const t = useT();
  const words = useUiText();
  const view = useCrewView();
  const conversationId = view.conversationId;
  const runs = useMemo(() => turns.map((turn) => turn.id), [turns]);
  const { meta, path } = useConversation(conversationId, runs);
  const [renaming, setRenaming] = useState(false);
  const [inspecting, setInspecting] = useState(false);
  const [name, setName] = useState("");
  const pill = useMenu(), pin = useMenu();
  const chat = view.selected!;
  const activity = view.activity(chat);
  const running = view.state.active.find((run) => run.conversationId === conversationId);
  const working = !!running || activity.queued;
  const report = (error: unknown) => view.report(problemText(error));
  const shown = new Set(path);
  const credits = turns.filter((turn) => shown.has(turn.id)).flatMap((turn) => turn.events).reduce((sum, event) => sum + (event.type === "turn" ? event.costUsd ?? 0 : 0), 0);
  const runningTurn = running ? turns.find((turn) => turn.id === running.runId) : undefined;
  const teammates = runningTurn ? delegations(runningTurn.events).filter((item) => item.status === "working").length : 0;
  const pinned = meta.pinned ? turns.find((turn) => turn.id === meta.pinned!.runId) : undefined;
  const pinnedText = pinned ? (meta.pinned!.side === "user" ? promptOf(pinned).text : replyText(pinned.events)) : "";

  async function rename() {
    setRenaming(false);
    const next = name.trim();
    if (!bot || !next || next === bot.name) return;
    try { await window.desktop.crew.saveBot(bot.id, { name: next, role: bot.role, personality: bot.personality, model: bot.model, color: bot.color }); await view.refresh(); }
    catch (error) { report(error); }
  }
  const entries: MenuEntry[] = [
    { id: "find", label: t("chatui.heading.find"), icon: <Search size={15} />, shortcut: `${MOD}F`, run: () => requestChat({ type: "find", conversationId: conversationId ?? undefined }) },
    { id: "fresh", label: t("chatui.heading.fresh"), hint: t("chatui.heading.freshHint"), icon: <SquarePlus size={15} />, shortcut: `${MOD}⇧K`, disabled: working, run: () => requestChat({ type: "start-fresh" }) },
    { id: "compact", label: t("chatui.heading.compact"), icon: <Eraser size={15} />, disabled: working || !turns.length, run: () => requestChat({ type: "compact" }) },
    { kind: "separator", id: "s1" },
    { id: "copy", label: t("chatui.heading.copyMarkdown"), icon: <Copy size={15} />, disabled: !turns.length,
      run: () => void chatApi.markdown(conversationId!).then((text) => window.desktop.copyText(text)).then(() => requestChat({ type: "toast", text: t("chatui.heading.copiedMarkdown") }), () => view.report(t("chatui.heading.copyFailed"))) },
    { id: "download", label: t("chatui.heading.download"), icon: <Download size={15} />, disabled: !turns.length, run: () => void chatApi.saveMarkdown(conversationId!).catch(report) },
    { kind: "separator", id: "s2" },
    { id: "usage", label: t("chatui.heading.usage", { credits: creditsLabel(creditsFromUsd(credits), undefined, words) }), hint: t("chatui.heading.usageHint"), icon: <Coins size={15} />, run: () => void window.desktop.openCredits().catch(report) },
    ...(bot ? [{ id: "rename", label: t("chatui.heading.rename"), icon: <Pencil size={15} />, run: () => { setName(bot.name); setRenaming(true); } }] : []),
    { id: "edit", label: bot ? t("chatui.heading.editProfile") : t("chatui.heading.editChannel"), icon: <Settings2 size={15} />, run: editProfile },
    { kind: "separator", id: "s3" },
    { id: "activity", label: t("chatui.heading.activity"), hint: t("chatui.heading.activityHint"), icon: <ListTree size={15} />, disabled: !turns.length, run: () => openActivityPanel(conversationId!) },
    { id: "inspect", label: t("chatui.inspector.title"), hint: t("chatui.heading.inspectorHint"), icon: <Braces size={15} />, disabled: !turns.length, run: () => setInspecting(true) },
  ];
  // Features' items for this kind of chat (a channel's call), after the app's own.
  const extra = chatHeadingItems.entries().filter((item) => item.appliesTo.includes(chat.kind));
  if (extra.length) entries.push({ kind: "separator", id: "s4" },
    ...extra.map((item): MenuEntry => ({ id: item.id, label: item.label(view), icon: item.icon, disabled: item.disabled?.(view) ?? false, run: () => item.run(view) })));

  return <>
    {renaming && bot ? <input className="crew-rename" aria-label={t("chatui.heading.renameBot")} autoFocus value={name} maxLength={40}
      onChange={(event) => setName(event.target.value)} onBlur={() => void rename()}
      onKeyDown={(event) => { if (event.key === "Enter") void rename(); else if (event.key === "Escape") setRenaming(false); }} />
      : <button type="button" className="crew-head-pill" aria-label={t("chatui.heading.menu", { name: bot?.name ?? channel?.name ?? "" })} aria-expanded={!!pill.anchor} title={bot ? t("chatui.heading.doubleClick") : undefined}
        onClick={(event) => pill.toggle(event.currentTarget)} onDoubleClick={() => { if (bot) { pill.close(); setName(bot.name); setRenaming(true); } }}>
        {bot ? <BotAvatar bot={bot} size={24} state={bot.paused ? undefined : avatarState(activity)} /> : <ChannelAvatar size={24} state={avatarState(activity)} />}
        <span className="truncate text-[13px] font-semibold">{bot?.name ?? channel?.name}</span>
        {bot?.role && <span className="hidden truncate text-meta text-muted min-[980px]:inline"><span aria-hidden="true">· </span>{bot.role}</span>}
        <ChevronDown size={13} className="flex-none text-muted" aria-hidden="true" />
      </button>}
    {teammates > 0 && <span className="crew-head-status"><Users size={13} className="me-1 inline" aria-hidden="true" />{t("chatui.heading.teammates")}</span>}
    {/* The header's right group: last in the bar whatever the window puts between (thread name, chief). */}
    <span className="order-last ms-auto flex shrink-0 items-center gap-1">
      {pinned && <button type="button" className="crew-head-button" aria-label={t("chatui.heading.pinned")} aria-expanded={!!pin.anchor} onClick={(event) => pin.toggle(event.currentTarget)}><Pin size={14} /></button>}
      {/* Stop lives once, in the message box (and Cmd/Ctrl+.). */}
    </span>
    {inspecting && <Inspector turns={turns} close={() => setInspecting(false)} />}
    {pill.anchor && <Menu label={t("chatui.heading.menu", { name: bot?.name ?? channel?.name ?? "" })} anchor={pill.anchor} close={pill.close} entries={entries} />}
    {pin.anchor && meta.pinned && <Menu label={t("chatui.heading.pinned")} anchor={pin.anchor} close={pin.close} align="end" entries={[
      { kind: "heading", id: "text", label: pinnedText.replace(/\s+/g, " ").slice(0, 120) || t("chatui.heading.pinned") },
      { id: "jump", label: t("chatui.heading.jump"), icon: <Pin size={15} />, run: () => requestChat({ type: "reveal", key: messageKey(meta.pinned!.runId, meta.pinned!.side), conversationId: conversationId ?? undefined }) },
      { id: "unpin", label: t("crew.sidebar.unpin"), icon: <PinOff size={15} />, run: () => {
        const previous = meta.pinned;
        void chatApi.pin(conversationId!, null).then(() => requestChat({ type: "toast", text: t("chatui.heading.unpinned"), undo: () => void chatApi.pin(conversationId!, previous).catch(report) }), report);
      } },
    ]} />}
  </>;
}
