import { useMemo, useState } from "react";
import { ChevronDown, Pin, PinOff, Users } from "lucide-react";
import { messageKey } from "../../../crew-chat-branches.js";
import type { CrewBot, CrewChannel, Turn } from "../../../shared.js";
import { BotAvatar, ChannelAvatar, avatarState } from "../Avatar.js";
import { Menu, MOD, useMenu, type MenuEntry } from "../../ui/index.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { chatHeadingItems } from "../slots/chat-menu.js";
import { delegations } from "../crew-events.js";
import { Inspector } from "./Inspector.js";
import { openActivityPanel } from "./activity/panel-model.js";
import { promptOf, replyText } from "./message-model.js";
import { requestChat } from "./commands-bus.js";
import { chatApi, problemText, useConversation } from "./useConversation.js";
import { useT } from "../locales/use-locale.js";
import { technicalNow } from "../discovery/gates.js";
import { useModelName } from "../../components/ModelPicker.js";
import { openSettings } from "../../components/SettingsDialog.js";
import { openPage, runCards, useRunCards } from "../automations/store.js";
import { accept, appearance, useAppearance } from "../features/appearance/api.js";
import { creditsFromUsd, creditsLabel, useUiText } from "../../ui/index.js";
import { botThreads } from "../bot-panel/model.js";
import { metaOf } from "../sidebar/folders.js";
import { openThread, threadActions } from "./thread-actions.js";
import { preparedPrompt } from "../composer/commands.js";
import { useCrewPlace } from "../places/context.js";
import { placeOfWorkspace } from "../places/model.js";

/** The most threads the header menu lists; the rest are in the panel's Threads tab. */
const MENU_THREADS = 8;

/**
 * The chat's part of the window header: the bot or channel (click for its menu, double-click a bot
 * to rename it), the pinned message, teammates at work, Stop, and the model it answers on.
 */
export function ChatHeading({ bot, channel, turns }: { bot?: CrewBot; channel?: CrewChannel; turns: Turn[] }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const conversationId = view.conversationId;
  const runs = useMemo(() => turns.map((turn) => turn.id), [turns]);
  const { meta } = useConversation(conversationId, runs);
  const [renaming, setRenaming] = useState(false);
  const [inspecting, setInspecting] = useState(false);
  const [name, setName] = useState("");
  const pill = useMenu(), pin = useMenu();
  const modelName = useModelName();
  const routine = useRunCards();
  const uiWords = useUiText();
  const look = useAppearance();
  // The conversation's spend so far, in credits: every response of every turn.
  const spent = turns.reduce((sum, turn) => sum + turn.events.reduce((cost, event) => cost + (event.type === "turn" ? event.costUsd ?? 0 : 0), 0), 0);
  const { places } = useCrewPlace();
  // Where this conversation works: the bot's own private folder, or a project folder of the person's.
  const place = placeOfWorkspace(view.state.conversations.find((entry) => entry.id === conversationId)?.workspace, places);
  const chat = view.selected!;
  const activity = view.activity(chat);
  const running = view.state.active.find((run) => run.conversationId === conversationId);
  const working = !!running || activity.queued;
  const report = (error: unknown) => view.report(problemText(error));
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
  // Only what can run now, one line each, no icons (the row menus have none): an action that cannot
  // run is left out rather than shown disabled, and usage lives in the panel, not in a menu.
  const has = turns.length > 0;
  const entries: MenuEntry[] = [...bot ? botThreadEntries(bot) : [],
    { id: "find", label: t("chatui.heading.find"), shortcut: `${MOD}F`, run: () => requestChat({ type: "find", conversationId: conversationId ?? undefined }) },
    ...(!working ? [{ id: "fresh", label: t("chatui.heading.fresh"), shortcut: `${MOD}⇧K`, run: () => requestChat({ type: "start-fresh" }) }] : []),
    ...(!working && has && technicalNow() ? [{ id: "compact", label: t("chatui.heading.compact"), run: () => requestChat({ type: "compact" }) }] : []),
    ...(has ? [{ kind: "separator" as const, id: "s1" },
      { id: "copy", label: t("chatui.heading.copyMarkdown"),
        run: () => void chatApi.markdown(conversationId!).then((text) => window.desktop.copyText(text)).then(() => requestChat({ type: "toast", text: t("chatui.heading.copiedMarkdown") }), () => view.report(t("chatui.heading.copyFailed"))) },
      { id: "download", label: t("chatui.heading.download"), run: () => void chatApi.saveMarkdown(conversationId!).catch(report) }] : []),
    { kind: "separator", id: "s2" },
    ...(bot ? [{ id: "rename", label: t("shellui.menu.rename"), run: () => { setName(bot.name); setRenaming(true); } }] : []),
    { id: "settings", label: t("shellui.menu.settings"), run: () => bot ? shell.openSettings(bot.id) : channel && shell.openChannelSettings(channel.id) },
    ...(bot ? [{ id: "model", label: t("chatActions.modelItem", { model: modelName(bot.model) }), run: () => shell.openSettings(bot.id, "model") }] : []),
    { kind: "separator" as const, id: "s3" },
    { id: "chat-activity", label: t("chatActions.chatActivity"), run: () => {}, submenu: [
      { id: "routine", label: t("chatActions.routine"), checked: routine, run: () => runCards.set(!routine) },
      { id: "tools", label: t("chatActions.toolActivity"), checked: look?.prefs.showSteps ?? true, run: () => void appearance.change({ showSteps: !(look?.prefs.showSteps ?? true) }).then(accept) },
    ] },
    { id: "runs", label: t("chatActions.runHistory"), run: () => openPage({ filter: { kind: chat.kind, id: chat.id }, view: "runs", panel: null, editing: null }) },
    ...(spent > 0 ? [{ id: "usage", label: t("chatActions.usage"), hint: creditsLabel(creditsFromUsd(spent), undefined, uiWords), run: () => openSettings("crew-spending") }] : []),
    ...(has ? [
      { id: "activity", label: t("chatui.heading.activity"), run: () => openActivityPanel(conversationId!) },
      // A skill review of this conversation; asked while the bot works, it waits for the turn to end.
      ...(bot ? [{ id: "review", label: t("chatActions.refineNow"), run: () => void chatApi.send(chat, preparedPrompt("refine", "", bot.name), working ? { mode: "queue" } : {})
        .then(() => { if (working) requestChat({ type: "toast", text: t("chatActions.refineLater") }); }, report) }] : []),
      ...(technicalNow() ? [{ id: "inspect", label: t("chatui.inspector.title"), run: () => setInspecting(true) }] : [])] : []),
  ];
  // Features' items for this kind of chat (a channel's call), after the app's own.
  const extra = chatHeadingItems.entries().filter((item) => item.appliesTo.includes(chat.kind));
  if (extra.length) entries.push({ kind: "separator", id: "s4" },
    ...extra.filter((item) => !item.disabled?.(view)).map((item): MenuEntry => ({ id: item.id, label: item.label(view), run: () => item.run(view) })));

  /** The bot's open threads (the one open checked), New thread, what can be done to the open thread, and About. */
  function botThreadEntries(bot: CrewBot): MenuEntry[] {
    const current = view.conversationId;
    const listed = botThreads(bot, view.state.conversations).open.filter((row) => row.main || !metaOf(bot, row.conversationId).done || row.conversationId === current).slice(0, MENU_THREADS);
    const thread = openThread(view);
    const actions = thread ? threadActions(bot, thread.conversationId, view, shell) : null;
    return [
      { kind: "heading", id: "threads", label: t("chatActions.threads") },
      ...listed.map((row): MenuEntry => ({ id: `thread-${row.conversationId}`, label: row.title, checked: row.conversationId === current,
        ...view.state.active.some((run) => run.conversationId === row.conversationId) ? { hint: t("shellui.status.working") } : {},
        run: () => view.select(row.chat) })),
      { id: "new-thread", label: t("shellui.threads.new"), run: () => void shell.newThread(bot.id) },
      ...actions ? [{ kind: "separator" as const, id: "thread-s" },
        { id: "pin-thread", label: actions.pinned ? t("chatActions.unpin") : t("chatActions.pin"), run: () => void actions.pin(!actions.pinned) },
        { id: "done-thread", label: t("chatActions.markDone"), run: () => void actions.markDone(true) },
        { id: "archive-thread", label: t("shellui.settings.row.archive"), run: () => void actions.archive() }] : [],
      { id: "about", label: t("chatActions.about", { name: bot.name }), run: () => shell.openPanel("activity") },
      { kind: "separator", id: "threads-end" },
    ];
  }

  return <>
    {renaming && bot ? <input className="crew-rename" aria-label={t("chatui.heading.renameBot")} autoFocus value={name} maxLength={40}
      onChange={(event) => setName(event.target.value)} onBlur={() => void rename()}
      onKeyDown={(event) => { if (event.key === "Enter") void rename(); else if (event.key === "Escape") setRenaming(false); }} />
      : <button type="button" className="crew-head-pill" aria-label={t("chatui.heading.menu", { name: bot?.name ?? channel?.name ?? "" })} aria-expanded={!!pill.anchor} title={bot ? t("chatui.heading.doubleClick") : undefined}
        onClick={(event) => pill.toggle(event.currentTarget)} onDoubleClick={() => { if (bot) { pill.close(); setName(bot.name); setRenaming(true); } }}>
        {bot ? <BotAvatar bot={bot} size={24} state={bot.paused ? undefined : avatarState(activity)} /> : <ChannelAvatar size={24} state={avatarState(activity)} />}
        <span className="truncate text-[13px] font-semibold">{bot?.name ?? channel?.name}</span>
        {bot?.role && <span className="hidden truncate text-meta text-muted min-[980px]:inline"><span aria-hidden="true">· </span>{bot.role}</span>}
        {bot && <span className="crew-head-tag" title={place.kind === "private" ? t("chatActions.privateTip") : place.path ?? place.name}>{place.name}</span>}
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
