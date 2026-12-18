import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { X } from "lucide-react";
import type { CrewBot, CrewChannel, CrewChat, CrewRoster, DesktopState, SkillRef, Turn } from "../../shared.js";
import { mergeTurns } from "../events.js";
import { DesktopLayout } from "../components/DesktopLayout.js";
import { BrandMark } from "../components/BrandMark.js";
import { AccountMenu } from "../components/AccountMenu.js";
import { SettingsHost } from "../components/SettingsDialog.js";
import { AccountUsagePanel } from "../components/AccountUsagePanel.js";
import { useConnectors } from "../components/Connectors.js";
import { WelcomeScreen } from "../components/WelcomeScreen.js";
import { BotAvatar, ChannelAvatar, avatarState } from "./Avatar.js";
import { BotEditor, ChannelEditor } from "./Editors.js";
import { CrewSidebar, chatConversation } from "./CrewSidebar.js";
import { CrewChat as ChatView } from "./chat/CrewChat.js";
import { ChatHeading } from "./chat/ChatHeading.js";
import type { ComposerHandle } from "./composer/CrewComposer.js";
import { BotProfile, ChannelProfile } from "./CrewProfile.js";
import { CrewEmpty } from "./CrewEmpty.js";
import { onOpenProfileTab } from "./slots/profile-tabs.js";
import { useFilePreview } from "./FilePreview.js";
import { ModelNames, modelNamer } from "../components/ModelPicker.js";
import { CrewViewContext } from "./view.js";
import { ConfirmDialog, type ConfirmRequest } from "./ConfirmDialog.js";
import { composerAccessories } from "./slots/composer.js";
import { headerActions } from "./slots/header.js";
import { overlays } from "./slots/overlays.js";
import { mainViews } from "./slots/main-views.js";
import { settingsSections } from "./slots/settings.js";
import { settingsWords } from "./settings-words.js";
import type { CrewActivity, CrewView } from "./slots/types.js";
import "./features/index.js";
import { useT } from "./locales/use-locale.js";

const emptyState: DesktopState = { projects: [], conversations: [], active: [], queued: [], limit: 1, browserChats: [], account: null, connected: false, models: [], promotionStatus: "loading", problem: null };
const emptyRoster: CrewRoster = { bots: [], channels: [] };
const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}`;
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

export function CrewApp() {
  const t = useT();
  const [state, setState] = useState<DesktopState>(emptyState);
  const [roster, setRoster] = useState<CrewRoster>(emptyRoster);
  const [selected, setSelected] = useState<CrewChat | null>(null);
  const [cache, setCache] = useState<Record<string, Turn[]>>({});
  const [speakers, setSpeakers] = useState<Record<string, Record<string, string>>>({});
  const [editing, setEditing] = useState<{ kind: "bot"; bot: CrewBot | null } | { kind: "channel"; channel: CrewChannel | null } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [asking, setAsking] = useState<{ request: ConfirmRequest; answer: (confirmed: boolean) => void } | null>(null);
  /** Chats whose message is being handed to the host (it waits there while queued for a run slot). */
  const [sending, setSending] = useState<ReadonlySet<string>>(new Set());
  const [signingIn, setSigningIn] = useState(false);
  const [checking, setChecking] = useState(true);
  const [completedRuns, setCompletedRuns] = useState(0);
  // A feature opened a profile tab: the layout shows the right-hand panel.
  const [reveal, setReveal] = useState(0);
  useEffect(() => onOpenProfileTab(() => setReveal((count) => count + 1)), []);
  const connectors = useConnectors();
  const composer = useRef<ComposerHandle>(null);
  const runCount = useRef(0);
  const conversationId = chatConversation(roster, selected);
  const bot = selected?.kind === "bot" ? roster.bots.find((entry) => entry.id === selected.id) : undefined;
  const channel = selected?.kind === "channel" ? roster.channels.find((entry) => entry.id === selected.id) : undefined;
  const lead = bot ?? roster.bots.find((entry) => entry.id === channel?.leadId);
  const turns = conversationId ? cache[conversationId] ?? [] : [];
  const running = !!conversationId && state.active.some((run) => run.conversationId === conversationId);
  const queued = !!conversationId && state.queued.some((entry) => entry.conversationId === conversationId);
  const startingHere = !!selected && sending.has(chatKey(selected));
  const review = connectors.reviewFor(conversationId);
  const files = turns.flatMap((turn) => turn.events).findLast((event) => event.type === "files")?.files ?? [];
  // A channel takes messages while it works: its rounds queue them (the rooms feature).
  const canSend = state.connected && (!!channel || (!running && !queued)) && !startingHere && !signingIn && !!lead;
  const defaultModel = state.models.find((model) => model.id === "experiential-large")?.id ?? state.models[0]?.id ?? "";
  const preview = useFilePreview(conversationId);
  const channelSpeakers = conversationId ? speakers[conversationId] ?? {} : {};
  const speakerOf = (runId: string) => roster.bots.find((entry) => entry.id === channelSpeakers[runId]) ?? lead;

  const refresh = useCallback(async (refreshConnection = false) => {
    try {
      const [next, crew] = await Promise.all([window.desktop.state(refreshConnection), window.desktop.crew.roster()]);
      setState(next); setRoster(crew); runCount.current = next.active.length;
      setSelected((current) => current && (current.kind === "bot" ? crew.bots : crew.channels).some((entry) => entry.id === current.id) ? current
        : crew.channels[0] ? { kind: "channel", id: crew.channels[0].id } : crew.bots[0] ? { kind: "bot", id: crew.bots[0].id } : null);
    } finally { setChecking(false); }
  }, []);
  const loadSpeakers = useCallback(async (chat: CrewChannel) => {
    const map = await window.desktop.crew.speakers(chat.id);
    setSpeakers((current) => ({ ...current, [chat.conversationId]: map }));
  }, []);
  useEffect(() => {
    const stop = window.desktop.onEvent((event) => {
      if (event.type === "connection-changed") void refresh().catch((failure) => setError(message(failure)));
      if (event.type === "crew-roster") void window.desktop.crew.roster().then(setRoster, (failure) => setError(message(failure)));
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
  const report = useCallback((problem: string) => setError(problem), []);
  /** Runs one of the bot's skills from its profile. */
  async function send(skill: SkillRef) {
    if (!selected || !canSend) return;
    const chat = selected, key = chatKey(chat);
    setSending((current) => new Set(current).add(key)); setError(null);
    try { await window.desktop.crew.send(chat, "", skill); await refresh(); }
    catch (failure) {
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
  async function remove(action: () => Promise<boolean>) {
    setError(null);
    try { if (await action()) await refresh(); } catch (failure) { setError(message(failure)); }
  }
  function saved(chat: CrewChat) {
    setEditing(null);
    void refresh().then(() => setSelected(chat)).catch((failure) => setError(message(failure)));
  }
  const select = useCallback((chat: CrewChat) => { setSelected(chat); setError(null); }, []);

  const activity = useCallback((chat: CrewChat): CrewActivity => {
    const id = chatConversation(roster, chat);
    return {
      working: state.active.some((run) => run.conversationId === id),
      queued: state.queued.some((entry) => entry.conversationId === id),
      awaitingApproval: connectors.reviews.some((entry) => entry.conversationId === id),
      unread: recordOf(roster, chat)?.unread === true,
    };
  }, [roster, state.active, state.queued, connectors.reviews]);
  const view: CrewView = useMemo(() => ({
    roster, state, selected, bot, channel, conversationId, turns, reviews: connectors.reviews, activity, select, report,
    refresh: () => refresh(), insert: (text: string) => composer.current?.insert(text),
    openSettings: (chat: CrewChat) => chat.kind === "bot" ? setEditing({ kind: "bot", bot: roster.bots.find((entry) => entry.id === chat.id) ?? null })
      : setEditing({ kind: "channel", channel: roster.channels.find((entry) => entry.id === chat.id) ?? null }),
    confirm: (request: ConfirmRequest) => new Promise<boolean>((resolve) => setAsking({ request, answer: (confirmed) => { setAsking(null); resolve(confirmed); } })),
  }), [roster, state, selected, bot, channel, conversationId, turns, connectors.reviews, activity, select, report, refresh]);

  // The first other chat that waits for the user, so its request is one click away.
  const waiting = connectors.reviews.find((entry) => entry.conversationId !== conversationId);
  const waitingChat = waiting ? [...roster.bots, ...roster.channels].find((entry) => entry.conversationId === waiting.conversationId) : undefined;
  const accountProps = { account: state.account, connected: state.connected, signingIn, switchDisabled: checking || state.active.length > 0 || sending.size > 0,
    onLogin: () => void signIn(), onCancel: () => void window.desktop.cancelLogin(),
    onRefresh: () => void refresh(true).catch((failure) => setError(message(failure))),
    onOpenCredits: () => void window.desktop.openCredits().catch(() => setError(t("crew.app.openCreditsFailed"))) };
  const navigation = <>
    <div className="flex items-center gap-2 px-2 py-3"><BrandMark /><span className="text-[13px] font-semibold">exp-code</span><span className="text-[13px] text-muted">Crew</span></div>
    <CrewSidebar view={view}
      newBot={() => setEditing({ kind: "bot", bot: null })}
      newChannel={() => roster.bots.length < 2 ? setError(t("crew.app.needTwoBots")) : setEditing({ kind: "channel", channel: null })}
      actions={{
        edit: (chat) => chat.kind === "bot" ? setEditing({ kind: "bot", bot: roster.bots.find((entry) => entry.id === chat.id) ?? null })
          : setEditing({ kind: "channel", channel: roster.channels.find((entry) => entry.id === chat.id) ?? null }),
        duplicate: (source) => void window.desktop.crew.duplicateBot(source.id).then((copy) => saved({ kind: "bot", id: copy.id }), (failure) => setError(message(failure))),
        remove: (chat) => void remove(() => chat.kind === "bot" ? window.desktop.crew.removeBot(chat.id) : window.desktop.crew.removeChannel(chat.id)),
      }} />
    {!signingIn && (state.connected || state.account) && <AccountUsagePanel key={state.account?.label} completedRuns={completedRuns}
      onOpen={() => void window.desktop.openCredits().catch(() => setError(t("crew.app.openCreditsFailed")))} />}
    <AccountMenu {...accountProps} />
  </>;
  const heading = <>
    <span className="shrink-0 text-[13px] text-muted">Crew</span>
    {(bot || channel) && <><span aria-hidden="true" className="text-line-strong">/</span>
      <span className="flex min-w-0 flex-1 items-center gap-2">
        <ChatHeading bot={bot} channel={channel} lead={lead} turns={turns}
          editProfile={() => bot ? setEditing({ kind: "bot", bot }) : channel && setEditing({ kind: "channel", channel })} />
        <span className="flex shrink-0 items-center gap-1">{headerActions.entries().map((action) => <Fragment key={action.id}>{action.render(view)}</Fragment>)}</span>
      </span>
    </>}
  </>;
  const notices = <>
    {error && <div role="alert" className="mx-6 mt-4 flex items-start gap-3 rounded-[10px] border border-danger/20 p-3 text-sm text-danger"><span>{error}</span><button className="ml-auto" aria-label={t("crew.app.dismissError")} onClick={() => setError(null)}><X size={16} /></button></div>}
    {state.connected && state.problem && <p role="alert" className="mx-6 mt-4 text-sm text-muted">{state.problem}</p>}
  </>;
  const launch = (skill: SkillRef) => void send(skill);
  const profile = bot ? <BotProfile bot={bot} conversation={state.conversations.find((entry) => entry.id === bot.conversationId)} connectors={connectors.rows} files={files}
    canRun={canSend} launch={launch} openFile={preview.open} edit={() => setEditing({ kind: "bot", bot })}
    remove={() => void remove(() => window.desktop.crew.removeBot(bot.id))} changed={(problem) => problem ? setError(problem) : void refresh().catch(() => {})} />
    : channel ? <ChannelProfile channel={channel} bots={roster.bots} files={files} canRun={canSend} launch={launch} openFile={preview.open}
      edit={() => setEditing({ kind: "channel", channel })} remove={() => void remove(() => window.desktop.crew.removeChannel(channel.id))} />
    : <div className="workspace-pane"><p className="text-xs leading-5 text-muted">{t("crew.app.chooseChat")}</p></div>;
  const signedOut = !state.connected && roster.bots.length === 0;
  const mainView = mainViews.entries().find((entry) => entry.applies(view));
  const status = review ? <span className="sr-only">{t("crew.app.approvalFor", { tool: review.tool })}</span>
    : queued || (startingHere && !running && state.active.length >= state.limit) ? t("crew.app.queued", { count: state.active.length })
    : startingHere ? t("crew.app.starting") : running ? t("crew.app.isWorking", { name: speakerOf(state.active.find((run) => run.conversationId === conversationId)?.runId ?? "")?.name ?? t("crew.app.theBot") }) : "";
  return <ModelNames.Provider value={modelNamer(state.models)}>
    <CrewViewContext.Provider value={view}>
      <DesktopLayout navigation={navigation} heading={heading} notices={notices} workspace={profile} revealWorkspace={reveal}>
        {signedOut ? <WelcomeScreen checking={checking} signingIn={signingIn} problem={state.problem} signIn={() => void signIn()} cancel={() => void window.desktop.cancelLogin()} retry={() => { setChecking(true); void refresh(true).catch((failure) => setError(message(failure))); }} />
          : !selected ? <CrewEmpty models={state.models} defaultModel={defaultModel} hasBots={roster.bots.length > 0} created={(chat) => saved(chat)} failed={(problem) => setError(problem)}
            newBot={() => setEditing({ kind: "bot", bot: null })} />
          : mainView ? mainView.render(view)
          : <ChatView key={conversationId ?? ""} chat={selected} conversationId={conversationId!} turns={turns} speakerOf={speakerOf} lead={lead}
            starting={startingHere} signingIn={signingIn} review={review ?? undefined} status={status} openFile={preview.open} composerRef={composer}
            notice={<>
              {!state.connected && <p className="mb-3 text-xs text-muted">{signingIn ? t("crew.app.finishSignIn") : state.problem ?? t("crew.app.signInToConnect")}</p>}
              {waitingChat && <button className="mb-3 text-xs text-accent" onClick={() => select("leadId" in waitingChat ? { kind: "channel", id: waitingChat.id } : { kind: "bot", id: waitingChat.id })}>
                {t("crew.app.waitingApproval", { name: waitingChat.name })}</button>}
            </>}
            empty={<div className="mx-auto max-w-[560px] pt-[10vh] text-center">
              <div className="mb-5 flex justify-center">{bot ? <BotAvatar bot={bot} size={64} /> : <ChannelAvatar size={64} />}</div>
              <h1 className="text-[20px] font-semibold tracking-[-0.02em]">{bot ? t("crew.app.sayHi", { name: bot.name }) : t("crew.app.channelReady", { name: channel?.name ?? t("crew.app.channel") })}</h1>
              <p className="mt-3 text-[13px] leading-5 text-muted">{bot ? t("crew.app.botIntro", { name: bot.name, model: modelNamer(state.models)(bot.model) }) : channelHint(channel, lead, t)}</p>
            </div>} />}
      </DesktopLayout>
      <SettingsHost {...accountProps} connectors={connectors.rows} connectorProblem={connectors.problem} conversations={[]} onAction={async () => {}}
        extraSections={settingsSections.entries().map((entry) => ({ id: `crew-${entry.id}`, label: entry.label, render: () => entry.render(view), rows: entry.rows?.(), advanced: entry.advanced }))} words={settingsWords()} />
      {editing?.kind === "bot" && <BotEditor bot={editing.bot} models={state.models} promotionStatus={state.promotionStatus} defaultModel={defaultModel}
        close={() => setEditing(null)} saved={(next) => saved({ kind: "bot", id: next.id })} />}
      {editing?.kind === "channel" && <ChannelEditor channel={editing.channel} bots={roster.bots} close={() => setEditing(null)} saved={(next) => saved({ kind: "channel", id: next.id })} />}
      {preview.dialog}
      {asking && <ConfirmDialog request={asking.request} answer={asking.answer} />}
      {overlays.entries().map((overlay) => <Fragment key={overlay.id}>{overlay.render(view)}</Fragment>)}
    </CrewViewContext.Provider>
  </ModelNames.Provider>;
}
