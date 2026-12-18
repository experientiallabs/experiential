import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowUp, X } from "lucide-react";
import type { CrewBot, CrewChannel, CrewChat, CrewRoster, DesktopState, SkillRef, Turn } from "../../shared.js";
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
import { CrewSidebar, chatConversation } from "./CrewSidebar.js";
import { CrewTurn } from "./CrewThread.js";
import { BotProfile, ChannelProfile } from "./CrewProfile.js";
import { CrewEmpty } from "./CrewEmpty.js";
import { useFilePreview } from "./FilePreview.js";
import { ModelNames, modelNamer } from "../components/ModelPicker.js";
import { CrewViewContext } from "./view.js";
import { ConfirmDialog, type ConfirmRequest } from "./ConfirmDialog.js";
import { composerAccessories, composerAddons } from "./slots/composer.js";
import { timelineSources } from "./slots/turns.js";
import { headerActions } from "./slots/header.js";
import { overlays } from "./slots/overlays.js";
import { mainViews } from "./slots/main-views.js";
import { settingsSections } from "./slots/settings.js";
import type { CrewActivity, CrewView } from "./slots/types.js";
import "./features/index.js";

const emptyState: DesktopState = { projects: [], conversations: [], active: [], queued: [], limit: 1, browserChats: [], account: null, connected: false, models: [], promotionStatus: "loading", problem: null };
const emptyRoster: CrewRoster = { bots: [], channels: [] };
const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}`;
/** Turns and feature rows in one list, by time; a row placed at a turn's start comes before it. */
function timeline(turns: Turn[], rows: readonly { key: string; at: number; node: ReactNode }[]): (Turn | { key: string; at: number; node: ReactNode })[] {
  if (!rows.length) return turns;
  const sorted = [...rows].sort((a, b) => a.at - b.at);
  const result: (Turn | { key: string; at: number; node: ReactNode })[] = [];
  let next = 0;
  for (const turn of turns) {
    const start = turn.events[0]?.ts ?? Number.POSITIVE_INFINITY;
    while (next < sorted.length && sorted[next]!.at <= start) result.push(sorted[next++]!);
    result.push(turn);
  }
  return [...result, ...sorted.slice(next)];
}
/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
const recordOf = (roster: CrewRoster, chat: CrewChat | null): CrewBot | CrewChannel | undefined =>
  !chat ? undefined : chat.kind === "bot" ? roster.bots.find((entry) => entry.id === chat.id) : roster.channels.find((entry) => entry.id === chat.id);

/** What an empty channel says about who answers, by its responder rule. */
function channelHint(channel: CrewChannel | undefined, lead: CrewBot | undefined): string {
  if ((channel?.extensions.rooms as { dm?: boolean } | undefined)?.dm) return "Reply here to continue the bot-to-bot conversation.";
  switch (channel?.responder) {
    case "everyone": return "Everyone responds unless you @mention specific bots.";
    case "mentioned": return "Mention a bot with @ to bring them in.";
    case "auto": return "A small model picks the best-fit bot for each message. @mention someone to choose them yourself.";
    default: return `${lead?.name ?? "The lead"} responds and hands parts of the work to the others. @mention someone else to choose them instead.`;
  }
}

export function CrewApp() {
  const [state, setState] = useState<DesktopState>(emptyState);
  const [roster, setRoster] = useState<CrewRoster>(emptyRoster);
  const [selected, setSelected] = useState<CrewChat | null>(null);
  const [cache, setCache] = useState<Record<string, Turn[]>>({});
  const [speakers, setSpeakers] = useState<Record<string, Record<string, string>>>({});
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [editing, setEditing] = useState<{ kind: "bot"; bot: CrewBot | null } | { kind: "channel"; channel: CrewChannel | null } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [asking, setAsking] = useState<{ request: ConfirmRequest; answer: (confirmed: boolean) => void } | null>(null);
  /** Chats whose message is being handed to the host (it waits there while queued for a run slot). */
  const [sending, setSending] = useState<ReadonlySet<string>>(new Set());
  const [signingIn, setSigningIn] = useState(false);
  const [checking, setChecking] = useState(true);
  const [completedRuns, setCompletedRuns] = useState(0);
  const connectors = useConnectors();
  const composer = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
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
  const prompt = selected ? drafts[chatKey(selected)] ?? "" : "";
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
  useEffect(() => { bottom.current?.scrollIntoView({ block: "end" }); }, [turns]);

  function setPrompt(value: string) {
    if (selected) setDrafts((current) => ({ ...current, [chatKey(selected)]: value }));
  }
  const report = useCallback((problem: string) => setError(problem), []);
  async function send(skill?: SkillRef) {
    if (!selected || (!prompt.trim() && !skill) || !canSend) return;
    const chat = selected, key = chatKey(chat), text = prompt;
    setSending((current) => new Set(current).add(key)); setError(null); setPrompt("");
    try { await window.desktop.crew.send(chat, text, skill); await refresh(); }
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
    refresh: () => refresh(), insert: (text: string) => { setPrompt(prompt ? `${prompt}${/\s$/.test(prompt) ? "" : " "}${text}` : text); composer.current?.focus(); },
    openSettings: (chat: CrewChat) => chat.kind === "bot" ? setEditing({ kind: "bot", bot: roster.bots.find((entry) => entry.id === chat.id) ?? null })
      : setEditing({ kind: "channel", channel: roster.channels.find((entry) => entry.id === chat.id) ?? null }),
    confirm: (request: ConfirmRequest) => new Promise<boolean>((resolve) => setAsking({ request, answer: (confirmed) => { setAsking(null); resolve(confirmed); } })),
  }), [roster, state, selected, bot, channel, conversationId, turns, connectors.reviews, activity, select, report, refresh, prompt]);

  // The first other chat that waits for the user, so its request is one click away.
  const waiting = connectors.reviews.find((entry) => entry.conversationId !== conversationId);
  const waitingChat = waiting ? [...roster.bots, ...roster.channels].find((entry) => entry.conversationId === waiting.conversationId) : undefined;
  const accountProps = { account: state.account, connected: state.connected, signingIn, switchDisabled: checking || state.active.length > 0 || sending.size > 0,
    onLogin: () => void signIn(), onCancel: () => void window.desktop.cancelLogin(),
    onRefresh: () => void refresh(true).catch((failure) => setError(message(failure))),
    onOpenCredits: () => void window.desktop.openCredits().catch(() => setError("Could not open the Credits page in your browser.")) };
  const navigation = <>
    <div className="flex items-center gap-2 px-2 py-3"><BrandMark /><span className="text-[13px] font-semibold">exp-code</span><span className="text-[13px] text-muted">Crew</span></div>
    <CrewSidebar view={view}
      newBot={() => setEditing({ kind: "bot", bot: null })}
      newChannel={() => roster.bots.length < 2 ? setError("Create at least two bots to start a channel.") : setEditing({ kind: "channel", channel: null })}
      actions={{
        edit: (chat) => chat.kind === "bot" ? setEditing({ kind: "bot", bot: roster.bots.find((entry) => entry.id === chat.id) ?? null })
          : setEditing({ kind: "channel", channel: roster.channels.find((entry) => entry.id === chat.id) ?? null }),
        duplicate: (source) => void window.desktop.crew.duplicateBot(source.id).then((copy) => saved({ kind: "bot", id: copy.id }), (failure) => setError(message(failure))),
        remove: (chat) => void remove(() => chat.kind === "bot" ? window.desktop.crew.removeBot(chat.id) : window.desktop.crew.removeChannel(chat.id)),
      }} />
    {!signingIn && (state.connected || state.account) && <AccountUsagePanel key={state.account?.label} completedRuns={completedRuns}
      onOpen={() => void window.desktop.openCredits().catch(() => setError("Could not open the Credits page in your browser."))} />}
    <AccountMenu {...accountProps} />
  </>;
  const heading = <>
    <span className="shrink-0 text-[13px] text-muted">Crew</span>
    {(bot || channel) && <><span aria-hidden="true" className="text-line-strong">/</span>
      {bot ? <BotAvatar bot={bot} size={22} state={avatarState(activity({ kind: "bot", id: bot.id }))} /> : <ChannelAvatar size={22} state={avatarState(activity({ kind: "channel", id: channel!.id }))} />}
      <span className="truncate text-[13px] font-semibold">{bot?.name ?? channel?.name}</span>
      {bot?.role && <span className="truncate text-xs text-muted">{bot.role}</span>}
      <span className="ml-auto flex shrink-0 items-center gap-1">{headerActions.entries().map((action) => <Fragment key={action.id}>{action.render(view)}</Fragment>)}</span>
    </>}
  </>;
  const notices = <>
    {error && <div role="alert" className="mx-6 mt-4 flex items-start gap-3 rounded-[10px] border border-danger/20 p-3 text-sm text-danger"><span>{error}</span><button className="ml-auto" aria-label="Dismiss error" onClick={() => setError(null)}><X size={16} /></button></div>}
    {state.connected && state.problem && <p role="alert" className="mx-6 mt-4 text-sm text-muted">{state.problem}</p>}
  </>;
  const launch = (skill: SkillRef) => void send(skill);
  const profile = bot ? <BotProfile bot={bot} conversation={state.conversations.find((entry) => entry.id === bot.conversationId)} connectors={connectors.rows} files={files}
    canRun={canSend} launch={launch} openFile={preview.open} edit={() => setEditing({ kind: "bot", bot })}
    remove={() => void remove(() => window.desktop.crew.removeBot(bot.id))} changed={(problem) => problem ? setError(problem) : void refresh().catch(() => {})} />
    : channel ? <ChannelProfile channel={channel} bots={roster.bots} files={files} canRun={canSend} launch={launch} openFile={preview.open}
      edit={() => setEditing({ kind: "channel", channel })} remove={() => void remove(() => window.desktop.crew.removeChannel(channel.id))} />
    : <div className="workspace-pane"><p className="text-xs leading-5 text-muted">Choose a bot or a channel to see its profile, skills and files.</p></div>;
  const signedOut = !state.connected && roster.bots.length === 0;
  const mainView = mainViews.entries().find((entry) => entry.applies(view));
  const status = review ? <span className="sr-only">Approval requested for {review.tool}</span>
    : queued || (startingHere && !running && state.active.length >= state.limit) ? `Queued: ${state.active.length} chats are working. This one starts when one finishes.`
    : startingHere ? "Starting..." : running ? `${speakerOf(state.active.find((run) => run.conversationId === conversationId)?.runId ?? "")?.name ?? "The bot"} is working` : "";
  return <ModelNames.Provider value={modelNamer(state.models)}>
    <CrewViewContext.Provider value={view}>
      <DesktopLayout navigation={navigation} heading={heading} notices={notices} workspace={profile}>
        {signedOut ? <WelcomeScreen checking={checking} signingIn={signingIn} problem={state.problem} signIn={() => void signIn()} cancel={() => void window.desktop.cancelLogin()} retry={() => { setChecking(true); void refresh(true).catch((failure) => setError(message(failure))); }} />
          : !selected ? <CrewEmpty models={state.models} defaultModel={defaultModel} hasBots={roster.bots.length > 0} created={(chat) => saved(chat)} failed={(problem) => setError(problem)}
            newBot={() => setEditing({ kind: "bot", bot: null })} />
          : mainView ? mainView.render(view)
          : <>
            <div className="min-h-0 flex-1 overflow-y-auto px-7">
              <div className="mx-auto max-w-[760px] space-y-8 py-8">
                {!turns.length && <div className="mx-auto max-w-[560px] pt-[10vh] text-center">
                  <div className="mb-5 flex justify-center">{bot ? <BotAvatar bot={bot} size={72} /> : <ChannelAvatar size={72} />}</div>
                  <h1 className="text-[26px] font-medium tracking-[-0.035em]">{bot ? `Say hi to ${bot.name}` : `${channel?.name ?? "Channel"} is ready`}</h1>
                  <p className="mt-3 text-sm leading-6 text-muted">{bot ? `${bot.name} works on your computer in its own folder, on ${modelNamer(state.models)(bot.model)}.` : channelHint(channel, lead)}</p>
                </div>}
                {timeline(turns, timelineSources.entries().flatMap((source) => source.rows(view))).map((item) => "node" in item ? <Fragment key={item.key}>{item.node}</Fragment>
                  : <CrewTurn key={item.id} turn={item} speaker={channel ? speakerOf(item.id) : bot} bots={roster.bots}
                    running={state.active.some((run) => run.runId === item.id)} answer={setPrompt} />)}
                <div ref={bottom} />
              </div>
            </div>
            <div className="mx-auto w-full max-w-[816px] shrink-0 px-7 pb-5 pt-3">
              {!state.connected && <p className="mb-3 text-xs text-muted">{signingIn ? "Finish signing in in your browser." : state.problem ?? "Sign in to connect your bots to their models."}</p>}
              {waitingChat && <button className="mb-3 text-xs text-accent" onClick={() => select("leadId" in waitingChat ? { kind: "channel", id: waitingChat.id } : { kind: "bot", id: waitingChat.id })}>
                {`${waitingChat.name} is waiting for your approval`}</button>}
              <ChatComposer inputRef={composer} value={prompt} onChange={setPrompt} onSubmit={() => void send()} running={running || queued}
                onStop={() => { if (conversationId) void window.desktop.stop(conversationId).catch((failure) => setError(message(failure))); }}
                sendDisabled={!prompt.trim() || !canSend}
                placeholder={composerAddons.entries().reduce<string | undefined>((found, addon) => found ?? addon.placeholder?.({ chat: selected, view }), undefined) ?? (bot ? `Message ${bot.name}...` : `Message ${channel?.name ?? "the channel"}...`)}
                above={<>{review && <ToolReview key={review.id} review={review} focusComposer={() => composer.current?.focus({ preventScroll: true })} />}
                  {composerAddons.entries().map((addon) => addon.render ? <Fragment key={addon.id}>{addon.render({ chat: selected, view, input: composer, value: prompt, setValue: setPrompt })}</Fragment> : null)}</>}
                runningAction={channel && <button type="submit" aria-label="Send" className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-accent text-on-accent transition-opacity hover:opacity-85 disabled:opacity-25" disabled={!prompt.trim() || !canSend}><ArrowUp aria-hidden size={18} strokeWidth={2.2} /></button>}
                tools={<span className="flex min-w-0 items-center gap-1">
                  {composerAccessories.entries().map((entry) => <Fragment key={entry.id}>{entry.render({ chat: selected, view })}</Fragment>)}
                  <span className="truncate px-1 text-[11px] text-muted" title="Model">{channel ? (channel.responder === "lead" ? `Lead: ${lead?.name ?? "none"} · ${lead ? modelNamer(state.models)(lead.model) : ""}` : `${channel.memberIds.length + 1} bots, each on its own model`) : bot ? modelNamer(state.models)(bot.model) : ""}</span>
                </span>}
                status={status} />
            </div>
          </>}
      </DesktopLayout>
      <SettingsHost {...accountProps} connectors={connectors.rows} connectorProblem={connectors.problem} conversations={[]} onAction={async () => {}}
        extraSections={settingsSections.entries().map((entry) => ({ id: `crew-${entry.id}`, label: entry.label, render: () => entry.render(view) }))} />
      {editing?.kind === "bot" && <BotEditor bot={editing.bot} models={state.models} promotionStatus={state.promotionStatus} defaultModel={defaultModel}
        close={() => setEditing(null)} saved={(next) => saved({ kind: "bot", id: next.id })} />}
      {editing?.kind === "channel" && <ChannelEditor channel={editing.channel} bots={roster.bots} close={() => setEditing(null)} saved={(next) => saved({ kind: "channel", id: next.id })} />}
      {preview.dialog}
      {asking && <ConfirmDialog request={asking.request} answer={asking.answer} />}
      {overlays.entries().map((overlay) => <Fragment key={overlay.id}>{overlay.render(view)}</Fragment>)}
    </CrewViewContext.Provider>
  </ModelNames.Provider>;
}
