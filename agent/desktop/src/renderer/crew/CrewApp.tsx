import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { X } from "lucide-react";
import type { CrewBot, CrewChannel, CrewChat, CrewFolder, CrewQueueItem, CrewRoster, CrewSendMode, CrewSettings, DesktopState, SkillRef, Turn } from "../../shared.js";
import { mergeTurns } from "../events.js";
import { DesktopLayout } from "../components/DesktopLayout.js";
import { ChatComposer } from "../components/ChatComposer.js";
import { BrandMark } from "../components/BrandMark.js";
import { AccountMenu } from "../components/AccountMenu.js";
import { SettingsHost } from "../components/SettingsDialog.js";
import { AccountUsagePanel } from "../components/AccountUsagePanel.js";
import { useConnectors, ToolReview } from "../components/Connectors.js";
import { WelcomeScreen } from "../components/WelcomeScreen.js";
import { BotAvatar, ChannelAvatar, avatarState } from "./Avatar.js";
import { BotEditor, ChannelEditor } from "./Editors.js";
import { CrewSidebar } from "./CrewSidebar.js";
import { CrewTurn } from "./CrewThread.js";
import { ChannelProfile } from "./CrewProfile.js";
import { ArchivedBots } from "./sidebar/ArchivedBots.js";
import { CommandPalette } from "./palette/CommandPalette.js";
import { ShortcutSheet } from "./palette/ShortcutSheet.js";
import { CrewShortcuts } from "./palette/CrewShortcuts.js";
import { BotSettingsPanel } from "./settings-panel/BotSettingsPanel.js";
import { BotGallery } from "./gallery/BotGallery.js";
import { BotPanel } from "./bot-panel/BotPanel.js";
import { QueueStrip } from "./bot-panel/QueueStrip.js";
import { CrewShellContext, type CrewChatStatus, type CrewPanelTab, type CrewShell } from "./shell.js";
import { chatConversations, lastTurnFailed, openConversation, workingStep } from "./status.js";
import { Toasts, useToasts } from "./Toasts.js";
import { CrewPlaceProvider, PlaceChip, PlacesRail } from "./places/index.js";
import { InboxPanel } from "./inbox/InboxPanel.js";
import { CrewHome } from "./inbox/CrewHome.js";
import { FindBar } from "./search/FindBar.js";
import { ChiefBadge, ChiefLabel } from "./ChiefBadge.js";
import { ChannelHolds } from "./channel/Holds.js";
import { FollowUp } from "./channel/FollowUp.js";
import "./channel/TurnSettings.js";
import { CrewEmpty } from "./CrewEmpty.js";
import { useFilePreview } from "./FilePreview.js";
import { ModelNames, modelNamer } from "../components/ModelPicker.js";
import { CrewViewContext } from "./view.js";
import { composerAccessories } from "./slots/composer.js";
import { headerActions } from "./slots/header.js";
import { overlays } from "./slots/overlays.js";
import { settingsSections } from "./slots/settings.js";
import type { CrewActivity, CrewView } from "./slots/types.js";
import "./features/index.js";

const emptyState: DesktopState = { projects: [], conversations: [], active: [], queued: [], limit: 1, browserChats: [], account: null, connected: false, models: [], promotionStatus: "loading", problem: null };
const emptyRoster: CrewRoster = { bots: [], channels: [] };
const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}${chat.thread ? `:${chat.thread}` : ""}`;
/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
const recordOf = (roster: CrewRoster, chat: CrewChat | null): CrewBot | CrewChannel | undefined =>
  !chat ? undefined : chat.kind === "bot" ? roster.bots.find((entry) => entry.id === chat.id) : roster.channels.find((entry) => entry.id === chat.id);

export function CrewApp() {
  const [state, setState] = useState<DesktopState>(emptyState);
  const [roster, setRoster] = useState<CrewRoster>(emptyRoster);
  const [selected, setSelected] = useState<CrewChat | null>(null);
  const [cache, setCache] = useState<Record<string, Turn[]>>({});
  const [speakers, setSpeakers] = useState<Record<string, Record<string, string>>>({});
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [editing, setEditing] = useState<{ kind: "bot"; bot: CrewBot | null } | { kind: "channel"; channel: CrewChannel | null } | null>(null);
  const [queue, setQueue] = useState<CrewQueueItem[]>([]);
  const [dialog, setDialog] = useState<"palette" | "shortcuts" | "gallery" | "archived" | null>(null);
  const [panelTab, setPanelTab] = useState<CrewPanelTab>("activity");
  const [settingsPage, setSettingsPage] = useState<{ botId: string; section?: string } | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [inboxOpen, setInboxOpen] = useState(false);
  const [findOpen, setFindOpen] = useState(false);
  const [crewSettings, setCrewSettings] = useState<CrewSettings | null>(null);
  const [newBotFolder, setNewBotFolder] = useState<CrewFolder | undefined>(undefined);
  const toasts = useToasts();
  const [error, setError] = useState<string | null>(null);
  /** Chats whose message is being handed to the host (it waits there while queued for a run slot). */
  const [sending, setSending] = useState<ReadonlySet<string>>(new Set());
  const [signingIn, setSigningIn] = useState(false);
  const [checking, setChecking] = useState(true);
  const [completedRuns, setCompletedRuns] = useState(0);
  const connectors = useConnectors();
  const composer = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const runCount = useRef(0);
  const conversationId = openConversation(roster, selected);
  const bot = selected?.kind === "bot" ? roster.bots.find((entry) => entry.id === selected.id) : undefined;
  const channel = selected?.kind === "channel" ? roster.channels.find((entry) => entry.id === selected.id) : undefined;
  const lead = bot ?? roster.bots.find((entry) => entry.id === channel?.leadId);
  const turns = conversationId ? cache[conversationId] ?? [] : [];
  const running = !!conversationId && state.active.some((run) => run.conversationId === conversationId);
  const queued = !!conversationId && state.queued.some((entry) => entry.conversationId === conversationId);
  const startingHere = !!selected && sending.has(chatKey(selected));
  const review = connectors.reviewFor(conversationId);
  const files = turns.flatMap((turn) => turn.events).findLast((event) => event.type === "files")?.files ?? [];
  const prompt = selected ? drafts[chatKey(selected)] ?? "" : "";
  // A message sent while the chat works waits in Crew's queue and starts when the turn ends.
  const canSend = state.connected && !startingHere && !signingIn && !!lead && !(bot?.archivedAt);
  const defaultModel = state.models.find((model) => model.id === "experiential-large")?.id ?? state.models[0]?.id ?? "";
  const preview = useFilePreview(conversationId);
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
      if (event.type === "crew-roster") {
        void window.desktop.crew.roster().then(setRoster, (failure) => setError(message(failure)));
        void window.desktop.crew.settings().then(setCrewSettings, () => {});
      }
      if (event.type === "crew-queue") setQueue(event.items);
      if (event.type === "events") setCache((current) => ({ ...current, [event.conversationId]: mergeTurns(current[event.conversationId] ?? [], [{ id: event.runId, index: event.index, events: event.events }]) }));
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
  // Another bot's settings close when the open bot changes.
  useEffect(() => { setSettingsPage((page) => page && page.botId !== bot?.id ? null : page); }, [bot?.id]);
  useEffect(() => { bottom.current?.scrollIntoView({ block: "end" }); }, [turns]);

  function setPrompt(value: string) {
    if (selected) setDrafts((current) => ({ ...current, [chatKey(selected)]: value }));
  }
  const report = useCallback((problem: string) => setError(problem), []);
  async function send(skill?: SkillRef, mode?: CrewSendMode) {
    if (!selected || (!prompt.trim() && !skill) || !canSend) return;
    const chat = selected, key = chatKey(chat), text = prompt;
    // One id per message, so a retried send (the window reloading mid-send) starts it once.
    const sendId = crypto.randomUUID();
    setSending((current) => new Set(current).add(key)); setError(null); setPrompt("");
    try { await window.desktop.crew.send(chat.kind === "bot" && conversationId !== roster.bots.find((entry) => entry.id === chat.id)?.conversationId ? { ...chat, thread: conversationId ?? undefined } : { kind: chat.kind, id: chat.id }, text, skill, { sendId, ...(mode ? { mode } : {}) }); await refresh(); }
    catch (failure) {
      setDrafts((current) => ({ ...current, [key]: current[key] || text }));
      const problem = message(failure);
      if (problem !== "Stopped before it started.") setError(problem);
    } finally { setSending((current) => { const next = new Set(current); next.delete(key); return next; }); }
  }
  async function signIn() {
    setSigningIn(true); setError(null);
    try { await window.desktop.login(); await refresh(true); }
    catch (failure) { setError(message(failure)); }
    finally { setSigningIn(false); }
  }
  function saved(chat: CrewChat) {
    setEditing(null);
    void refresh().then(() => setSelected(chat)).catch((failure) => setError(message(failure)));
  }
  const select = useCallback((chat: CrewChat | null) => { setSelected(chat); setError(null); if (!chat) setInboxOpen(false); }, []);

  const activity = useCallback((chat: CrewChat): CrewActivity => {
    const ids = chatConversations(roster, chat);
    return {
      working: state.active.some((run) => ids.includes(run.conversationId)),
      queued: state.queued.some((entry) => !!entry.conversationId && ids.includes(entry.conversationId)) || queue.some((item) => ids.includes(item.conversationId) && item.reason !== "failed"),
      awaitingApproval: connectors.reviews.some((entry) => ids.includes(entry.conversationId)),
      unread: !chat.thread && recordOf(roster, chat)?.unread === true,
    };
  }, [roster, state.active, state.queued, queue, connectors.reviews]);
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
      updatedAt: updated.length ? Math.max(...updated) : null,
    };
  }, [roster, state.active, state.conversations, queue, cache, activity]);
  const view: CrewView = useMemo(() => ({
    roster, state, selected, bot, channel, conversationId, turns, reviews: connectors.reviews, activity, select, report,
    refresh: () => refresh(), insert: (text: string) => { setPrompt(prompt ? `${prompt}${/\s$/.test(prompt) ? "" : " "}${text}` : text); composer.current?.focus(); },
  }), [roster, state, selected, bot, channel, conversationId, turns, connectors.reviews, activity, select, report, refresh, prompt]);

  // The first other chat that waits for the user, so its request is one click away.
  const waiting = connectors.reviews.find((entry) => entry.conversationId !== conversationId);
  const waitingChat = waiting ? [...roster.bots, ...roster.channels].find((entry) => entry.conversationId === waiting.conversationId) : undefined;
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
    openSettings: (botId, section) => { setSelected((current) => current?.kind === "bot" && current.id === botId ? current : { kind: "bot", id: botId }); setSettingsPage({ botId, ...(section ? { section } : {}) }); showPanel(); },
    openPanel: (tab) => { setSettingsPage(null); setPanelTab(tab); showPanel(); },
    newBot: (folder) => { setNewBotFolder(folder); setEditing({ kind: "bot", bot: null }); },
    newChannel: () => roster.bots.filter((entry) => entry.archivedAt === null).length < 2 ? setError("Create at least two bots to start a channel.") : setEditing({ kind: "channel", channel: null }),
    newThread: (botId) => run(async () => { const chat = await window.desktop.crew.newThread(botId); setSelected(chat); composer.current?.focus(); }),
    edit: (chat) => chat.kind === "bot" ? shell.openSettings(chat.id) : setEditing({ kind: "channel", channel: roster.channels.find((entry) => entry.id === chat.id) ?? null }),
    removeBot: (target) => void run(async () => {
      if (!await window.desktop.crew.removeBot(target.id)) return;
      toasts.push(`Deleted ${target.name}`, () => run(async () => { if (await window.desktop.crew.restoreBot(target.id)) setSelected({ kind: "bot", id: target.id }); }));
    }),
    removeChannel: (target) => void run(() => window.desktop.crew.removeChannel(target.id)),
    toast: toasts.push, run,
    toggleSidebar: () => document.getElementById("conversation-sidebar-toggle")?.click(),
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
    openFind: () => { if (conversationId) setFindOpen(true); },
    toggleInbox: () => { setInboxOpen((open) => !open); showPanel(); },
    inboxOpen,
    crewSettings,
    refreshSettings: async () => setCrewSettings(await window.desktop.crew.settings()),
  };
  const chiefId = crewSettings?.chiefId ?? null;
  const accountProps = { account: state.account, connected: state.connected, signingIn, switchDisabled: checking || state.active.length > 0 || sending.size > 0,
    onLogin: () => void signIn(), onCancel: () => void window.desktop.cancelLogin(),
    onRefresh: () => void refresh(true).catch((failure) => setError(message(failure))),
    onOpenCredits: () => void window.desktop.openCredits().catch(() => setError("Could not open the Credits page in your browser.")) };
  const navigation = <>
    <div className="flex items-center gap-2 px-2 py-3"><BrandMark /><span className="text-[13px] font-semibold">exp-code</span><span className="text-[13px] text-muted">Crew</span></div>
    <CrewSidebar />
    {!signingIn && (state.connected || state.account) && <AccountUsagePanel key={state.account?.label} completedRuns={completedRuns}
      onOpen={() => void window.desktop.openCredits().catch(() => setError("Could not open the Credits page in your browser."))} />}
    <AccountMenu {...accountProps} />
  </>;
  const heading = <>
    <span className="shrink-0 text-[13px] text-muted">Crew</span>
    {(bot || channel) && <><span aria-hidden="true" className="text-line-strong">/</span>
      {bot ? <span className="relative flex"><BotAvatar bot={bot} size={22} state={avatarState(activity({ kind: "bot", id: bot.id }))} />{bot.id === chiefId && <ChiefBadge size={10} />}</span> : <ChannelAvatar size={22} state={avatarState(activity({ kind: "channel", id: channel!.id }))} />}
      <span className="truncate text-[13px] font-semibold">{bot?.name ?? channel?.name}</span>
      {bot && selected?.thread && selected.thread !== bot.conversationId ? <><span aria-hidden="true" className="text-line-strong">/</span>
        <span className="truncate text-[13px]">{state.conversations.find((entry) => entry.id === selected.thread)?.title ?? "Thread"}</span></>
        : bot?.role && <span className="truncate text-xs text-muted">{bot.role}</span>}
      {bot && bot.id === chiefId && <ChiefLabel />}
      {bot?.paused && <span className="shrink-0 text-xs text-muted">Paused</span>}
      <span className="ml-auto flex shrink-0 items-center gap-1">{headerActions.entries().map((action) => <Fragment key={action.id}>{action.render(view)}</Fragment>)}</span>
    </>}
  </>;
  const notices = <>
    {error && <div role="alert" className="mx-6 mt-4 flex items-start gap-3 rounded-[10px] border border-danger/20 p-3 text-sm text-danger"><span>{error}</span><button className="ml-auto" aria-label="Dismiss error" onClick={() => setError(null)}><X size={16} /></button></div>}
    {state.connected && state.problem && <p role="alert" className="mx-6 mt-4 text-sm text-muted">{state.problem}</p>}
  </>;
  const launch = (skill: SkillRef) => void send(skill);
  const profile = inboxOpen ? <InboxPanel close={() => setInboxOpen(false)} />
    : bot && settingsPage?.botId === bot.id ? <BotSettingsPanel key={bot.id} bot={bot} section={settingsPage.section} close={() => setSettingsPage(null)} />
    : bot ? <BotPanel bot={bot} conversation={state.conversations.find((entry) => entry.id === bot.conversationId)} connectors={connectors.rows} files={files}
      canRun={canSend} launch={launch} openFile={preview.open} edit={() => shell.openSettings(bot.id)} tab={panelTab} setTab={setPanelTab}
      remove={() => shell.removeBot(bot)} changed={(problem) => problem ? setError(problem) : void refresh().catch(() => {})} />
    : channel ? <ChannelProfile channel={channel} bots={roster.bots} files={files} canRun={canSend} launch={launch} openFile={preview.open}
      edit={() => setEditing({ kind: "channel", channel })} remove={() => shell.removeChannel(channel)} />
    : <div className="workspace-pane"><p className="text-xs leading-5 text-muted">Choose a bot or a channel to see its profile, skills and files.</p></div>;
  const signedOut = !state.connected && roster.bots.length === 0;
  const waitingHere = queue.filter((item) => item.conversationId === conversationId).length;
  const statusLine = review ? <span className="sr-only">Approval requested for {review.tool}</span>
    : bot?.paused ? `${bot.name} is paused. Messages wait until you resume it.`
    : waitingHere && !running ? `${waitingHere} waiting`
    : queued || (startingHere && !running && state.active.length >= state.limit) ? `Queued: ${state.active.length} chats are working. This one starts when one finishes.`
    : startingHere ? "Starting..." : running ? `${speakerOf(state.active.find((run) => run.conversationId === conversationId)?.runId ?? "")?.name ?? "The bot"} is working` : "";
  return <ModelNames.Provider value={modelNamer(state.models)}>
    <CrewViewContext.Provider value={view}><CrewShellContext.Provider value={shell}><CrewPlaceProvider>
      <div className="crew-window">
      <PlacesRail />
      <DesktopLayout navigation={navigation} heading={heading} notices={notices} workspace={profile}>
        {signedOut ? <WelcomeScreen checking={checking} signingIn={signingIn} problem={state.problem} signIn={() => void signIn()} cancel={() => void window.desktop.cancelLogin()} retry={() => { setChecking(true); void refresh(true).catch((failure) => setError(message(failure))); }} />
          : !selected && roster.bots.length > 0 ? <CrewHome openInbox={() => { setInboxOpen(true); showPanel(); }} />
          : !selected ? <CrewEmpty models={state.models} defaultModel={defaultModel} hasBots={roster.bots.length > 0} created={(chat) => saved(chat)} failed={(problem) => setError(problem)}
            newBot={() => setEditing({ kind: "bot", bot: null })} />
          : <>
            {findOpen && conversationId && <FindBar key={conversationId} conversationId={conversationId} close={() => { setFindOpen(false); composer.current?.focus(); }} />}
            <div className="min-h-0 flex-1 overflow-y-auto px-7">
              <div className="mx-auto max-w-[760px] space-y-8 py-8">
                {!turns.length && <div className="mx-auto max-w-[560px] pt-[10vh] text-center">
                  <div className="mb-5 flex justify-center">{bot ? <BotAvatar bot={bot} size={72} /> : <ChannelAvatar size={72} />}</div>
                  <h1 className="text-[26px] font-medium tracking-[-0.035em]">{bot ? `Say hi to ${bot.name}` : `${channel?.name ?? "Channel"} is ready`}</h1>
                  <p className="mt-3 text-sm leading-6 text-muted">{bot ? `${bot.name} works on your computer in its own folder, on ${modelNamer(state.models)(bot.model)}.` : `${lead?.name ?? "The lead"} reads your message and hands parts of the work to the others, who work at the same time on their own models.`}</p>
                </div>}
                {turns.map((turn) => <div key={turn.id} id={`crew-turn-${turn.id}`}><CrewTurn turn={turn} speaker={channel ? speakerOf(turn.id) : bot} bots={roster.bots}
                  running={state.active.some((run) => run.runId === turn.id)} answer={setPrompt} /></div>)}
                <div ref={bottom} />
              </div>
            </div>
            <div className="mx-auto w-full max-w-[816px] shrink-0 px-7 pb-5 pt-3">
              {!state.connected && <p className="mb-3 text-xs text-muted">{signingIn ? "Finish signing in in your browser." : state.problem ?? "Sign in to connect your bots to their models."}</p>}
              {waitingChat && <button className="mb-3 text-xs text-accent" onClick={() => select("leadId" in waitingChat ? { kind: "channel", id: waitingChat.id } : { kind: "bot", id: waitingChat.id })}>
                {`${waitingChat.name} is waiting for your approval`}</button>}
              {channel && <ChannelHolds channel={channel} />}
              <QueueStrip conversationId={conversationId} />
              <ChatComposer inputRef={composer} value={prompt} onChange={setPrompt} onSubmit={() => void send(undefined, running ? "steer" : undefined)} running={running || queued}
                runningAction={prompt.trim() && running ? <FollowUp disabled={!canSend} send={(mode) => void send(undefined, mode)} /> : undefined}
                onStop={() => { if (conversationId) void window.desktop.stop(conversationId).catch((failure) => setError(message(failure))); }}
                sendDisabled={!prompt.trim() || !canSend} placeholder={bot ? `Message ${bot.name}...` : `Message ${channel?.name ?? "the channel"}...`}
                above={review && <ToolReview key={review.id} review={review} focusComposer={() => composer.current?.focus({ preventScroll: true })} />}
                tools={<span className="flex min-w-0 items-center gap-1">
                  <PlaceChip chat={selected} />
                  {composerAccessories.entries().map((entry) => <Fragment key={entry.id}>{entry.render({ chat: selected, view })}</Fragment>)}
                  <span className="truncate px-1 text-[11px] text-muted" title="Model">{channel ? `Lead: ${lead?.name ?? "none"} · ${lead ? modelNamer(state.models)(lead.model) : ""}` : bot ? modelNamer(state.models)(bot.model) : ""}</span>
                </span>}
                status={statusLine} />
            </div>
          </>}
      </DesktopLayout>
      </div>
      <SettingsHost {...accountProps} connectors={connectors.rows} connectorProblem={connectors.problem} conversations={[]} onAction={async () => {}}
        extraSections={settingsSections.entries().map((entry) => ({ id: `crew-${entry.id}`, label: entry.label, render: () => entry.render(view) }))} />
      {editing?.kind === "bot" && <BotEditor bot={editing.bot} folder={editing.bot ? undefined : newBotFolder} models={state.models} promotionStatus={state.promotionStatus} defaultModel={defaultModel}
        close={() => setEditing(null)} saved={(next) => saved({ kind: "bot", id: next.id })} />}
      {editing?.kind === "channel" && <ChannelEditor channel={editing.channel} bots={roster.bots} close={() => setEditing(null)} saved={(next) => saved({ kind: "channel", id: next.id })} />}
      {preview.dialog}
      {dialog === "palette" && <CommandPalette close={() => setDialog(null)} />}
      {dialog === "shortcuts" && <ShortcutSheet close={() => setDialog(null)} />}
      {dialog === "gallery" && <BotGallery close={() => setDialog(null)} />}
      {dialog === "archived" && <ArchivedBots close={() => setDialog(null)} />}
      <CrewShortcuts />
      <Toasts toasts={toasts.toasts} dismiss={toasts.dismiss} />
      {overlays.entries().map((overlay) => <Fragment key={overlay.id}>{overlay.render(view)}</Fragment>)}
    </CrewPlaceProvider></CrewShellContext.Provider></CrewViewContext.Provider>
  </ModelNames.Provider>;
}
