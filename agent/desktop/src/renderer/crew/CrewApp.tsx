import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { UnavailableConnectors } from "../components/connector-fixes.js";
import { regrantAfterReconnect } from "./features/connect/regrant.js";
import { X } from "lucide-react";
import type { CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewFolder, CrewQueueItem, CrewRoster, CrewSendMode, CrewSettings, DesktopState, SkillRef, Turn } from "../../shared.js";
import { mergeTurns, withApproval } from "../events.js";
import { DesktopLayout } from "../components/DesktopLayout.js";
import { BrandMark } from "../components/BrandMark.js";
import { SettingsHost } from "../components/SettingsDialog.js";
import { AccountUsageCard } from "../components/AccountUsagePanel.js";
import { useConnectors } from "../components/Connectors.js";
import { WelcomeScreen } from "../components/WelcomeScreen.js";
import { BotAvatar, ChannelAvatar, avatarState } from "./Avatar.js";
import { BotEditor, ChannelEditor } from "./Editors.js";
import { CrewSidebar, chatConversation } from "./CrewSidebar.js";
import { CrewChat as ChatView } from "./chat/CrewChat.js";
import { ChatHeading } from "./chat/ChatHeading.js";
import { FIND_SLOT_ID } from "./chat/FindBar.js";
import { useChatRequests } from "./chat/commands-bus.js";
import type { ComposerHandle } from "./composer/CrewComposer.js";
import { ChannelProfile } from "./CrewProfile.js";
import { ArchivedBots } from "./sidebar/ArchivedBots.js";
import { CommandPalette } from "./palette/CommandPalette.js";
import { ShortcutSheet } from "./palette/ShortcutSheet.js";
import { CrewShortcuts } from "./palette/CrewShortcuts.js";
import { BotSettingsPanel } from "./settings-panel/BotSettingsPanel.js";
import { ChannelSettingsPanel } from "./settings-panel/ChannelSettingsPanel.js";
import { openWorkFor } from "./workspace/WorkView.js";
import { BotGallery } from "./gallery/BotGallery.js";
import { BotPanel } from "./bot-panel/BotPanel.js";
import { CrewShellContext, type CrewChatStatus, type CrewShell, type NewBotPreset } from "./shell.js";
import { chatConversations, lastTurnFailed, openConversation, workingStep } from "./status.js";
import { CrewPlaceProvider, PlacesRail } from "./places/index.js";
import { InboxPanel } from "./inbox/InboxPanel.js";
import { CrewHome } from "./inbox/CrewHome.js";
import { ChiefBadge, ChiefLabel } from "./ChiefBadge.js";
import { ChannelHolds } from "./channel/Holds.js";
import "./channel/TurnSettings.js";
import { CrewEmpty } from "./CrewEmpty.js";
import { useOnboardingShown } from "./features/shell/onboarding.js";
import { useWaitingTurns } from "./features/rooms/waiting.js";
import { newestLine, rowsApi, useRowLines } from "./features/rows/store.js";
import { onOpenProfileTab, profileRoute, profileTabs } from "./slots/profile-tabs.js";
import { openFilePane } from "./chat/cards/index.js";
import { ModelNames, modelNamer } from "../components/ModelPicker.js";
import { useCloudStore } from "./cloud/store.js";
import { CrewViewContext } from "./view.js";
import { Button, ConfirmDialog, ToastProvider, UiText, useToast, type ConfirmRequest } from "../ui/index.js";
import { useCrewUiWords } from "./ui-words.js";
import { crewToastAnchor, watchCrewToastAnchor } from "./toast-anchor.js";
import { composerAccessories } from "./slots/composer.js";
import { headerActions } from "./slots/header.js";
import { overlays } from "./slots/overlays.js";
import { windowNotices } from "./slots/notices.js";
import { mainViews } from "./slots/main-views.js";
import { settingsSections } from "./slots/settings.js";
import { accountWords, settingsWords } from "./settings-words.js";
import { crewSettingsPages } from "./settings-pages.js";
import type { CrewActivity, CrewView } from "./slots/types.js";
import "./features/index.js";
import { registerWorkspaceCommands } from "./workspace/index.js";
import { usePanelExposure } from "./discovery/panel.js";
import { CrewAccountMenu } from "./features/help/account.js";
import { HistoryButtons } from "./features/navigation/parts.js";
import { IconColumn } from "./sidebar/IconColumn.js";
import { rememberedTab, rememberTab } from "./panel-memory.js";
import { toggleSidebarIcons } from "../components/sidebar-layout.js";
import { currentLocale, useT } from "./locales/use-locale.js";

registerWorkspaceCommands();

const emptyState: DesktopState = { projects: [], conversations: [], active: [], queued: [], limit: 1, browserChats: [], account: null, connected: false, models: [], promotionStatus: "loading", problem: null };
const emptyRoster: CrewRoster = { bots: [], channels: [] };
const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}${chat.thread ? `:${chat.thread}` : ""}`;
/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
const recordOf = (roster: CrewRoster, chat: CrewChat | null): CrewBot | CrewChannel | undefined =>
  !chat ? undefined : chat.kind === "bot" ? roster.bots.find((entry) => entry.id === chat.id) : roster.channels.find((entry) => entry.id === chat.id);

/** What an empty channel says about who answers, by its responder rule. */
function channelHint(channel: CrewChannel | undefined, lead: CrewBot | undefined, t: ReturnType<typeof useT>): string {
  if ((channel?.extensions.rooms as { dm?: boolean } | undefined)?.dm) return t("crew.app.channelHint.dm");
  switch (channel?.responder) {
    case "everyone": return t("crew.app.channelHint.everyone");
    case "mentioned": return t("crew.app.channelHint.mentioned");
    case "auto": return t("crew.app.channelHint.auto");
    default: return t("crew.app.channelHint.lead", { lead: lead?.name ?? t("crew.app.theLead") });
  }
}

/** Crew with the shared ui layer's words in the window's language and the one toast stack. */
export function CrewApp() {
  return <UiText.Provider value={useCrewUiWords()}><ToastProvider anchor={crewToastAnchor} watchAnchor={watchCrewToastAnchor}><CrewWindow /></ToastProvider></UiText.Provider>;
}

function CrewWindow() {
  const cloudModels = useCloudStore().models;
  const t = useT();
  const onboardingShown = useOnboardingShown();
  const [state, setState] = useState<DesktopState>(emptyState);
  const [roster, setRoster] = useState<CrewRoster>(emptyRoster);
  const [selected, setSelected] = useState<CrewChat | null>(null);
  const [cache, setCache] = useState<Record<string, Turn[]>>({});
  const [speakers, setSpeakers] = useState<Record<string, Record<string, string>>>({});
  const [editing, setEditing] = useState<{ kind: "bot"; bot: CrewBot | null } | { kind: "channel"; channel: CrewChannel | null } | null>(null);
  const [queue, setQueue] = useState<CrewQueueItem[]>([]);
  const [dialog, setDialog] = useState<"palette" | "shortcuts" | "gallery" | "archived" | null>(null);
  const [panelTab, setPanelTabState] = useState<string>("activity");
  // Each bot or channel reopens on the panel tab it had last (panel-memory.ts).
  const panelOwner = useRef("");
  // A tab asked for while another chat opens (the threads menu item) wins over the one remembered.
  const askedTab = useRef<{ tab: string; at: number } | null>(null);
  const setPanelTab = useCallback((tab: string) => { setPanelTabState(tab); if (panelOwner.current) rememberTab(panelOwner.current, tab); }, []);
  // The settings of a bot or channel shown in the right panel; `at` reopens a section asked for again.
  const [settingsPage, setSettingsPage] = useState<{ kind: CrewChatKind; id: string; section?: string; at: number } | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [inboxOpen, setInboxOpen] = useState(false);
  const [crewSettings, setCrewSettings] = useState<CrewSettings | null>(null);
  const [newBotFolder, setNewBotFolder] = useState<CrewFolder | undefined>(undefined);
  const [newBotPreset, setNewBotPreset] = useState<NewBotPreset | undefined>(undefined);
  const toasts = useToast();
  const toast = useCallback((text: string, undo?: () => void | Promise<unknown>) => { toasts.push(text, undo ? { undo } : {}); }, [toasts]);
  // Chat toasts (requestChat "toast") go to the window's one toast stack, once however many chats are open.
  useChatRequests((request) => {
    if (request.type === "toast") toasts.push(request.text, { ...request.undo ? { undo: request.undo } : {}, ...request.action ? { action: request.action } : {}, ...request.key ? { key: request.key } : {} });
    if (request.type === "dismiss-toast") toasts.dismissKey(request.key);
  });
  const [error, setError] = useState<string | null>(null);
  const [asking, setAsking] = useState<{ request: ConfirmRequest; answer: (confirmed: boolean) => void } | null>(null);
  /** Chats whose message is being handed to the host (it waits there while queued for a run slot). */
  const [sending, setSending] = useState<ReadonlySet<string>>(new Set());
  const [signingIn, setSigningIn] = useState(false);
  // Signed out from the account menu: the sign-in screen stands in for the chats until the next sign-in.
  const [leftAccount, setLeftAccount] = useState(false);
  const [checking, setChecking] = useState(true);
  const [completedRuns, setCompletedRuns] = useState(0);
  // A feature opened a profile tab: the layout shows the right-hand panel.
  const [reveal, setReveal] = useState(0);
  // The right panel waits for a bot's first real work, then opens once on Files (discovery/panel.ts).
  const panelHeld = usePanelExposure(() => { setSettingsPage(null); setPanelTab("files"); setReveal((count) => count + 1); });
  // A page asked for with `openProfileTab`; routed after the render, so a chat selected in the same step is the open one.
  const [asked, setAsked] = useState<{ id: string } | null>(null);
  useEffect(() => onOpenProfileTab((id) => setAsked({ id })), []);
  const connectors = useConnectors();
  const composer = useRef<ComposerHandle>(null);
  const runCount = useRef(0);
  const conversationId = openConversation(roster, selected);
  // Each conversation's last line and unread reply (a thread's unread is its own, not its bot's).
  const lines = useRowLines();
  const bot = selected?.kind === "bot" ? roster.bots.find((entry) => entry.id === selected.id) : undefined;
  const channel = selected?.kind === "channel" ? roster.channels.find((entry) => entry.id === selected.id) : undefined;
  const lead = bot ?? roster.bots.find((entry) => entry.id === channel?.leadId);
  const turns = conversationId ? cache[conversationId] ?? [] : [];
  const running = !!conversationId && state.active.some((run) => run.conversationId === conversationId);
  const queued = !!conversationId && state.queued.some((entry) => entry.conversationId === conversationId);
  const startingHere = !!selected && sending.has(chatKey(selected));
  const review = connectors.reviewFor(conversationId);
  // A message sent while the chat works waits in Crew's queue (or goes into the turn) and starts when it can.
  const canSend = state.connected && !startingHere && !signingIn && !!lead && !(bot?.archivedAt);
  const defaultModel = state.models.find((model) => model.id === "experiential-large")?.id ?? state.models[0]?.id ?? "";
  // A file from the profile panel opens beside the chat, like a file link in a reply.
  const openFile = useCallback((path: string) => { if (conversationId) openFilePane(conversationId, path); }, [conversationId]);
  const channelSpeakers = conversationId ? speakers[conversationId] ?? {} : {};
  const speakerOf = (runId: string) => roster.bots.find((entry) => entry.id === channelSpeakers[runId]) ?? lead;

  const refresh = useCallback(async (refreshConnection = false) => {
    try {
      const [next, crew, waiting, settings] = await Promise.all([window.desktop.state(refreshConnection), window.desktop.crew.roster(), window.desktop.crew.queue(), window.desktop.crew.settings()]);
      setState(next); setRoster(crew); setQueue(waiting); setCrewSettings(settings); runCount.current = next.active.length;
      const usable = (chat: CrewChat) => chat.kind === "bot" ? crew.bots.some((entry) => entry.id === chat.id && entry.archivedAt === null && (!chat.thread || entry.conversationId === chat.thread || entry.threads.includes(chat.thread)))
        : crew.channels.some((entry) => entry.id === chat.id);
      const firstBot = crew.bots.find((entry) => entry.archivedAt === null);
      setSelected((current) => current && usable(current) ? current
        : crew.channels[0] ? { kind: "channel", id: crew.channels[0].id } : firstBot ? { kind: "bot", id: firstBot.id } : null);
    } finally { setChecking(false); }
  }, []);
  const loadSpeakers = useCallback(async (chat: CrewChannel) => {
    const map = await window.desktop.crew.speakers(chat.id);
    setSpeakers((current) => ({ ...current, [chat.conversationId]: map }));
  }, []);
  useEffect(() => {
    const stop = window.desktop.onEvent((event) => {
      if (event.type === "connection-changed") void refresh().catch((failure) => setError(message(failure)));
      // Titles of threads live on their conversations, so a roster change rereads the app state too.
      if (event.type === "crew-roster") void refresh().catch((failure) => setError(message(failure)));
      if (event.type === "crew-queue") setQueue(event.items);
      if (event.type === "events") setCache((current) => ({ ...current, [event.conversationId]: mergeTurns(current[event.conversationId] ?? [], [{ id: event.runId, index: event.index, events: event.events }]) }));
      if (event.type === "approval-settled") setCache((current) => ({ ...current, [event.conversationId]: withApproval(current[event.conversationId] ?? [], event.runId, event.record) }));
      if (event.type === "state") {
        const ended = runCount.current > event.active.length;
        runCount.current = event.active.length;
        setState((current) => ({ ...current, active: event.active, queued: event.queued, limit: event.limit }));
        if (ended) { setCompletedRuns((count) => count + 1); void refresh().catch((failure) => setError(message(failure))); }
      }
      if (event.type === "error") setError(event.message);
    });
    void refresh().catch((failure) => setError(message(failure)));
    return stop;
  }, [refresh]);
  useEffect(() => {
    if (!conversationId) return;
    let current = true;
    void window.desktop.history(conversationId).then((history) => {
      if (current) setCache((cached) => ({ ...cached, [conversationId]: mergeTurns(cached[conversationId] ?? [], history) }));
    }).catch((failure) => { if (current) setError(message(failure)); });
    return () => { current = false; };
  }, [conversationId]);
  // A channel's speakers change when one of its runs starts.
  const channelRunId = channel ? state.active.find((run) => run.conversationId === channel.conversationId)?.runId : undefined;
  useEffect(() => { if (channel) void loadSpeakers(channel).catch(() => {}); }, [channel?.id, channelRunId, loadSpeakers]);
  // Opening a chat reads its reply.
  const openRecord = recordOf(roster, selected);
  useEffect(() => {
    if (selected && openRecord?.unread && !running) void window.desktop.crew.markRead(selected).then(() => window.desktop.crew.roster()).then(setRoster).catch(() => {});
  }, [selected, openRecord?.unread, running]);
  const openUnread = !!conversationId && lines[conversationId]?.unread === true;
  useEffect(() => { if (conversationId && openUnread && !running) void rowsApi.read([conversationId]).catch(() => {}); }, [conversationId, openUnread, running]);
  // Another chat's settings close when the open bot or channel changes; its panel opens on Activity.
  const openId = bot?.id ?? channel?.id;
  useEffect(() => {
    panelOwner.current = openId ? `${bot ? "bot" : "channel"}:${openId}` : "";
    const asked = askedTab.current;
    askedTab.current = null;
    if (asked && Date.now() - asked.at < 1000) setPanelTab(asked.tab);
    else if (openId) setPanelTabState(rememberedTab(panelOwner.current) ?? "activity");
  }, [openId]);
  useEffect(() => { setSettingsPage((page) => page && page.id !== openId ? null : page); }, [openId]);
  const report = useCallback((problem: string) => setError(problem), []);
  /** Runs one of the bot's skills from its profile. */
  async function send(skill: SkillRef) {
    if (!selected || !canSend) return;
    const chat = selected, key = chatKey(chat);
    setSending((current) => new Set(current).add(key)); setError(null);
    try { await window.desktop.crew.send(chat, "", skill, { sendId: crypto.randomUUID() }); await refresh(); }
    catch (failure) {
      const problem = message(failure);
      if (problem !== "Stopped before it started.") setError(problem);
    } finally { setSending((current) => { const next = new Set(current); next.delete(key); return next; }); }
  }
  // The view's runSkill reads the latest `send` (the chat and whether it can send now).
  const launch = useRef(send);
  launch.current = send;
  async function signIn() {
    setSigningIn(true); setError(null);
    try { await window.desktop.login(); setLeftAccount(false); await refresh(true); }
    catch (failure) { setError(message(failure)); }
    finally { setSigningIn(false); }
  }
  function saved(chat: CrewChat) {
    setEditing(null);
    void refresh().then(() => setSelected(chat)).catch((failure) => setError(message(failure)));
  }
  const select = useCallback((chat: CrewChat | null) => { setSelected(chat); setError(null); if (!chat) setInboxOpen(false); }, []);
  // While the starter crew is being made: whether the person clicked or typed anywhere (a chat, a
  // Workspace page, Settings, the Inbox), which means they moved on and stay where they went.
  const starterMoved = useRef<(() => boolean) | null>(null);
  function starterStarting() {
    let moved = false;
    const mark = () => { moved = true; };
    window.addEventListener("pointerdown", mark, true);
    window.addEventListener("keydown", mark, true);
    starterMoved.current = () => { window.removeEventListener("pointerdown", mark, true); window.removeEventListener("keydown", mark, true); return moved; };
  }
  /** The starter crew is made: open its channel, unless the person went somewhere else meanwhile. */
  function starterMade(chat: CrewChat) {
    const moved = starterMoved.current?.() ?? false;
    starterMoved.current = null;
    void refresh().then(() => { if (!moved) setSelected(chat); }).catch((failure) => setError(message(failure)));
  }

  // A channel message waiting inside its round (a member busy elsewhere) is queued too, not idle.
  const waitingTurns = useWaitingTurns();
  const activity = useCallback((chat: CrewChat): CrewActivity => {
    const ids = chatConversations(roster, chat);
    return {
      working: state.active.some((run) => ids.includes(run.conversationId)),
      queued: state.queued.some((entry) => !!entry.conversationId && ids.includes(entry.conversationId)) || queue.some((item) => ids.includes(item.conversationId) && item.reason !== "failed" && item.reason !== "stopped")
        || ids.some((id) => waitingTurns.has(id)),
      awaitingApproval: connectors.reviews.some((entry) => ids.includes(entry.conversationId)),
      unread: chat.thread ? lines[chat.thread]?.unread === true : recordOf(roster, chat)?.unread === true,
    };
  }, [roster, state.active, state.queued, queue, connectors.reviews, waitingTurns, lines]);
  const status = useCallback((chat: CrewChat): CrewChatStatus => {
    const ids = chatConversations(roster, chat);
    const record = recordOf(roster, chat);
    const running = state.active.find((run) => ids.includes(run.conversationId));
    const updated = state.conversations.filter((entry) => ids.includes(entry.id)).map((entry) => entry.updatedAt);
    return {
      ...activity(chat),
      paused: chat.kind === "bot" && (record as CrewBot | undefined)?.paused === true,
      archived: chat.kind === "bot" && (record as CrewBot | undefined)?.archivedAt != null,
      failed: !running && ids.some((id) => lastTurnFailed(cache[id] ?? [])),
      step: running ? workingStep(cache[running.conversationId]?.find((turn) => turn.id === running.runId)) : null,
      waiting: queue.filter((item) => ids.includes(item.conversationId)).length,
      last: newestLine(lines, ids),
      updatedAt: updated.length ? Math.max(...updated) : null,
    };
  }, [roster, state.active, state.conversations, queue, cache, activity, lines]);
  const view: CrewView = useMemo(() => ({
    roster, state, selected, bot, channel, conversationId, turns, reviews: connectors.reviews, activity, select, report,
    refresh: () => refresh(), insert: (text: string) => composer.current?.insert(text), runSkill: (skill: SkillRef) => void launch.current(skill),
    openSettings: (chat: CrewChat) => chat.kind === "bot" ? setEditing({ kind: "bot", bot: roster.bots.find((entry) => entry.id === chat.id) ?? null })
      : setEditing({ kind: "channel", channel: roster.channels.find((entry) => entry.id === chat.id) ?? null }),
    confirm: (request: ConfirmRequest) => new Promise<boolean>((resolve) => setAsking({ request, answer: (confirmed) => { setAsking(null); resolve(confirmed); } })),
  }), [roster, state, selected, bot, channel, conversationId, turns, connectors.reviews, activity, select, report, refresh]);

  function showPanel() {
    const toggle = document.getElementById("workspace-panel-toggle");
    if (toggle?.getAttribute("aria-expanded") === "false") toggle.click();
  }
  const run = useCallback(async (action: () => Promise<unknown>) => {
    setError(null);
    try { await action(); } catch (failure) { setError(message(failure)); }
    await refresh().catch(() => {});
  }, [refresh]);
  const shell: CrewShell = {
    queue, status, conversationOf: (chat) => openConversation(roster, chat), renaming, setRenaming,
    openPalette: () => setDialog("palette"), openShortcuts: () => setDialog("shortcuts"),
    openGallery: () => setDialog("gallery"), openArchived: () => setDialog("archived"),
    openSettings: (botId, section) => { setSelected((current) => current?.kind === "bot" && current.id === botId ? current : { kind: "bot", id: botId }); setSettingsPage({ kind: "bot", id: botId, ...(section ? { section } : {}), at: Date.now() }); showPanel(); },
    openChannelSettings: (channelId, section) => { setSelected((current) => current?.kind === "channel" && current.id === channelId ? current : { kind: "channel", id: channelId }); setSettingsPage({ kind: "channel", id: channelId, ...(section ? { section } : {}), at: Date.now() }); showPanel(); },
    openPanel: (tab) => { setSettingsPage(null); askedTab.current = { tab, at: Date.now() }; setPanelTab(tab); showPanel(); },
    newBot: (folder, preset) => { setNewBotFolder(folder); setNewBotPreset(preset); setEditing({ kind: "bot", bot: null }); },
    newChannel: () => roster.bots.filter((entry) => entry.archivedAt === null).length < 2 ? setError(t("crew.app.needTwoBots")) : setEditing({ kind: "channel", channel: null }),
    // The message box waits while the thread is made: what the person types next goes into the new thread, never the one left.
    newThread: (botId) => run(async () => {
      composer.current?.hold(true);
      try { const chat = await window.desktop.crew.newThread(botId); setSelected(chat); } finally { composer.current?.hold(false); }
      composer.current?.focus();
    }),
    edit: (chat) => chat.kind === "bot" ? shell.openSettings(chat.id) : setEditing({ kind: "channel", channel: roster.channels.find((entry) => entry.id === chat.id) ?? null }),
    removeBot: (target) => void run(async () => {
      // A working bot is not deleted: its work is stopped by the person, or the bot archived instead.
      if (status({ kind: "bot", id: target.id }).working) {
        toasts.push(t("roster.delete.working", { name: target.name }), { action: { label: t("roster.delete.archiveInstead"), run: () => void run(() => window.desktop.crew.archiveBot(target.id, true)) } });
        return;
      }
      if (!await window.desktop.crew.removeBot(target.id)) return;
      toast(t("ui.deleted", { name: target.name }), () => run(async () => { if (await window.desktop.crew.restoreBot(target.id)) setSelected({ kind: "bot", id: target.id }); }));
    }),
    removeChannel: (target) => void run(() => window.desktop.crew.removeChannel(target.id)),
    toast, run,
    // Cmd/Ctrl+\: the sidebar's icon column and back (the header's toggle still hides it).
    toggleSidebar: () => { if (document.getElementById("conversation-sidebar-toggle")?.getAttribute("aria-expanded") === "false") document.getElementById("conversation-sidebar-toggle")?.click(); else toggleSidebarIcons(); },
    focusComposer: () => composer.current?.focus(),
    reveal: (hit) => {
      if (hit.chat) setSelected(hit.chat.kind === "bot" && hit.chat.thread === roster.bots.find((entry) => entry.id === hit.chat!.id)?.conversationId ? { kind: "bot", id: hit.chat.id } : hit.chat);
      // The turn renders once its conversation's history loads.
      let tries = 0;
      const find = () => {
        const element = document.getElementById(`crew-turn-${hit.runId}`);
        if (element) { element.scrollIntoView({ block: "center" }); element.classList.remove("crew-turn-reveal"); void element.offsetWidth; element.classList.add("crew-turn-reveal"); }
        else if (tries++ < 40) setTimeout(find, 50);
      };
      setTimeout(find, 0);
    },
    toggleInbox: () => { setInboxOpen((open) => !open); showPanel(); },
    inboxOpen,
    crewSettings,
    refreshSettings: async () => setCrewSettings(await window.desktop.crew.settings()),
  };
  // `openProfileTab(id)`: a page of the open chat, wherever it lives (panel tab, settings section, work view).
  useEffect(() => {
    if (!asked) return;
    setAsked(null);
    const chat = selected, id = asked.id;
    if (!chat) return;
    switch (profileRoute(id, chat.kind)) {
      case "panel": shell.openPanel(id); setReveal((count) => count + 1); return;
      case "settings": if (chat.kind === "bot") shell.openSettings(chat.id, id === "about" ? "overview" : id); else shell.openChannelSettings(chat.id, id); return;
      case "work": {
        const entry = profileTabs.entries().find((candidate) => candidate.id === id);
        if (entry) openWorkFor(entry, { chat, bot, channel, view });
        return;
      }
      case null: return;
    }
  }, [asked, selected]);
  const chiefId = crewSettings?.chiefId ?? null;
  const accountProps = { account: state.account, connected: state.connected, signingIn, switchDisabled: checking || state.active.length > 0 || sending.size > 0,
    onLogin: () => void signIn(), onCancel: () => void window.desktop.cancelLogin(),
    onRefresh: () => void refresh(true).catch((failure) => setError(message(failure))),
    onOpenCredits: () => void window.desktop.openCredits().catch(() => setError(t("crew.app.openCreditsFailed"))), text: accountWords() };
  const navigation = <>
    <div className="flex items-center gap-2 px-2 py-3"><BrandMark /><span className="whitespace-nowrap text-[13px] font-semibold">Exp Desktop</span><span className="text-[13px] text-muted">Crew</span><HistoryButtons /></div>
    <CrewSidebar />
    {/* One account row; credits and the daily plan show on its hover (the one place they live). */}
    <CrewAccountMenu {...accountProps} signOut={async () => { await window.desktop.logout(); setLeftAccount(true); setSelected(null); await refresh(); }} peek={!signingIn && (state.connected || state.account) ? (open) => <AccountUsageCard key={state.account?.label} open={open}
      completedRuns={completedRuns} text={accountProps.text} locale={currentLocale()}
      onOpen={() => void window.desktop.openCredits().catch(() => setError(t("crew.app.openCreditsFailed")))} /> : undefined} />
  </>;
  // The open chat's name and menu, then its actions; the sidebar's brand already says Crew.
  const mainView = selected ? mainViews.entries().find((entry) => entry.applies(view)) : undefined;
  const heading = mainView?.header ? mainView.header(view) : <>
    {(bot || channel) && <>
      <span className="flex min-w-0 flex-1 items-center gap-2">
        <ChatHeading bot={bot} channel={channel} turns={turns} />
        {bot && selected?.thread && selected.thread !== bot.conversationId && <><span aria-hidden="true" className="text-line-strong">/</span>
          <span className="truncate text-[13px]">{state.conversations.find((entry) => entry.id === selected.thread)?.title ?? t("shellui.app.thread")}</span>
          <button type="button" className="crew-head-back" onClick={() => select({ kind: "bot", id: bot.id })}>{t("chatActions.backToMain")}</button></>}
        {bot && bot.id === chiefId && <ChiefLabel />}
        <span className="order-last flex shrink-0 items-center gap-1"><span id={FIND_SLOT_ID} className="contents" />{headerActions.entries().map((action) => <Fragment key={action.id}>{action.render(view)}</Fragment>)}</span>
      </span>
    </>}
  </>;
  const notices = <>
    {error && <div role="alert" className="mx-6 mt-4 flex items-start gap-3 rounded-surface border border-danger/20 p-3 text-sm text-danger"><span>{error}</span><button className="ms-auto" aria-label={t("crew.app.dismissError")} onClick={() => setError(null)}><X size={16} /></button></div>}
    <UnavailableConnectors reconnected={(conversationId, id) => regrantAfterReconnect(conversationId, id).then(() => refresh())} />
    {state.connected && state.problem && <p role="alert" className="mx-6 mt-4 text-sm text-muted">{state.problem}</p>}
    {windowNotices.entries().map((notice) => <Fragment key={notice.id}>{notice.render(view)}</Fragment>)}
  </>;
  const settingsExtras = { conversation: bot ? state.conversations.find((entry) => entry.id === bot.conversationId) : undefined, connectors: connectors.rows,
    changed: (problem?: string) => problem ? setError(problem) : void refresh().catch(() => {}) };
  const profile = inboxOpen ? <InboxPanel close={() => setInboxOpen(false)} />
    : mainView?.panel ? <>{mainView.panel(view)}</>
    : bot && settingsPage?.kind === "bot" && settingsPage.id === bot.id ? <BotSettingsPanel key={`${bot.id}:${settingsPage.at}`} bot={bot} section={settingsPage.section} close={() => setSettingsPage(null)} extras={settingsExtras} />
    : bot ? <BotPanel bot={bot} tab={panelTab} setTab={setPanelTab} />
    : channel && settingsPage?.kind === "channel" && settingsPage.id === channel.id ? <ChannelSettingsPanel key={`${channel.id}:${settingsPage.at}`} channel={channel} section={settingsPage.section}
      close={() => setSettingsPage(null)} />
    : channel ? <ChannelProfile channel={channel} bots={roster.bots} tab={panelTab} setTab={setPanelTab} />
    : null;
  const signedOut = !state.connected && (roster.bots.length === 0 || leftAccount);
  const statusLine = review ? <span className="sr-only">{t("crew.app.approvalFor", { tool: review.tool })}</span>
    // Waiting messages count themselves in the message box's queue strip.
    : queued || (startingHere && !running && state.active.length >= state.limit) ? t("crew.app.queued", { count: state.active.length })
    : startingHere ? t("crew.app.starting") : running
    // The presence line under the transcript says what the bot is doing; the composer only announces it.
    ? <span className="sr-only">{t("crew.app.isWorking", { name: speakerOf(state.active.find((run) => run.conversationId === conversationId)?.runId ?? "")?.name ?? t("crew.app.theBot") })}</span> : "";
  // A cloud bot's model is named from the cloud's own list when the gateway's does not carry it.
  const gatewayName = modelNamer(state.models);
  const modelName = (id: string) => { const named = gatewayName(id); return named !== id ? named : cloudModels?.find((entry) => entry.slug === id)?.name ?? id; };
  return <ModelNames.Provider value={modelName}>
    <CrewViewContext.Provider value={view}><CrewShellContext.Provider value={shell}><CrewPlaceProvider>
      <div className="crew-window">
      <PlacesRail />
      <DesktopLayout navigation={navigation} iconNavigation={<IconColumn />} heading={heading} notices={notices} workspace={profile} revealWorkspace={reveal} rightHeld={panelHeld}>
        {signedOut ? <WelcomeScreen crew checking={checking} signingIn={signingIn} problem={state.problem} signIn={() => void signIn()}
          reset={state.loginUnreadable ? () => void window.desktop.logout().then(() => refresh(true)).catch((failure) => setError(message(failure))) : undefined} cancel={() => void window.desktop.cancelLogin()} retry={() => { setChecking(true); void refresh(true).catch((failure) => setError(message(failure))); }} />
          : !selected && roster.bots.length > 0 ? <CrewHome openInbox={() => { setInboxOpen(true); showPanel(); }} />
          // The first-run setup stands in for the empty page; it is not drawn behind it.
          : !selected && onboardingShown ? <section className="min-h-0 flex-1" aria-hidden="true" />
          : !selected ? <CrewEmpty models={state.models} defaultModel={defaultModel} hasBots={roster.bots.length > 0} starting={starterStarting} created={starterMade} failed={(problem) => { starterMoved.current?.(); starterMoved.current = null; setError(problem); }}
            newBot={() => setEditing({ kind: "bot", bot: null })} />
          : mainView ? mainView.render(view)
          : <ChatView key={conversationId ?? ""} chat={selected} conversationId={conversationId!} turns={turns} speakerOf={speakerOf} lead={lead}
            starting={startingHere} signingIn={signingIn} review={review ?? undefined} status={statusLine} openFile={openFile} composerRef={composer}
            notice={<>
              {/* The engine's status: why the bots cannot reach their models, with Sign in when that is the fix. */}
              {!state.connected && <p className="crew-status-row" role="status">{signingIn ? t("crew.app.finishSignIn") : state.problem ?? t("crew.app.signInToConnect")}
                {!signingIn && !state.account && <Button size="sm" variant="primary" onClick={() => void signIn()}>{t("chatActions.signIn")}</Button>}</p>}
              {channel && <ChannelHolds channel={channel} />}
            </>}
            empty={<div className="mx-auto max-w-[560px] pt-[10vh] text-center">
              <div className="mb-5 flex justify-center">{bot ? <BotAvatar bot={bot} size={64} /> : <ChannelAvatar size={64} />}</div>
              <h1 className="text-[20px] font-semibold tracking-[-0.02em]">{bot ? t("crew.app.sayHi", { name: bot.name }) : t("crew.app.channelReady", { name: channel?.name ?? t("crew.app.channel") })}</h1>
              <p className="mt-3 text-[13px] leading-5 text-muted">{bot ? t("crew.app.botIntro", { name: bot.name, model: modelNamer(state.models)(bot.model) }) : channelHint(channel, lead, t)}</p>
            </div>} />}
      </DesktopLayout>
      </div>
      <SettingsHost {...accountProps} models={state.models.length} connectors={connectors.rows} connectorProblem={connectors.problem} conversations={[]} onAction={async () => {}}
        extraSections={settingsSections.entries().map((entry) => ({ id: `crew-${entry.id}`, label: entry.label, render: () => entry.render(view), rows: entry.rows?.(), advanced: entry.advanced }))} words={settingsWords()} hiddenSections={["archived"]} pages={crewSettingsPages()} />
      {editing?.kind === "bot" && <BotEditor bot={editing.bot} folder={editing.bot ? undefined : newBotFolder} preset={editing.bot ? undefined : newBotPreset} models={state.models} promotionStatus={state.promotionStatus}
        defaultModel={crewSettings?.botDefaults?.model ?? defaultModel}
        close={() => setEditing(null)} saved={(next) => saved({ kind: "bot", id: next.id })} />}
      {editing?.kind === "channel" && <ChannelEditor channel={editing.channel} bots={roster.bots} close={() => setEditing(null)} saved={(next) => saved({ kind: "channel", id: next.id })} />}
      {asking && <ConfirmDialog request={asking.request} answer={asking.answer} />}
      {dialog === "palette" && <CommandPalette close={() => setDialog(null)} />}
      {dialog === "shortcuts" && <ShortcutSheet close={() => setDialog(null)} />}
      {dialog === "gallery" && <BotGallery close={() => setDialog(null)} />}
      {dialog === "archived" && <ArchivedBots close={() => setDialog(null)} />}
      <CrewShortcuts />
      {overlays.entries().map((overlay) => <Fragment key={overlay.id}>{overlay.render(view)}</Fragment>)}
    </CrewPlaceProvider></CrewShellContext.Provider></CrewViewContext.Provider>
  </ModelNames.Provider>;
}
