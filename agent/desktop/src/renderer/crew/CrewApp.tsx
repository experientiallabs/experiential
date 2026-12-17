import { useCallback, useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { CrewBot, CrewChat, CrewRoster, CrewTeam, DesktopState, FilePreview, SkillRef, Turn } from "../../shared.js";
import { mergeTurns } from "../events.js";
import { DesktopLayout } from "../components/DesktopLayout.js";
import { ChatComposer } from "../components/ChatComposer.js";
import { BrandMark } from "../components/BrandMark.js";
import { AccountMenu } from "../components/AccountMenu.js";
import { SettingsHost } from "../components/SettingsDialog.js";
import { AccountUsagePanel } from "../components/AccountUsagePanel.js";
import { useConnectors, ToolReview } from "../components/Connectors.js";
import { WelcomeScreen } from "../components/WelcomeScreen.js";
import { BotAvatar, TeamAvatar } from "./Avatar.js";
import { BotEditor, TeamEditor } from "./Editors.js";
import { CrewSidebar, chatConversation } from "./CrewSidebar.js";
import { CrewTurn } from "./CrewThread.js";
import { BotProfile, TeamProfile } from "./CrewProfile.js";
import { CrewEmpty } from "./CrewEmpty.js";
import { useFilePreview } from "./FilePreview.js";
import { ModelNames, modelNamer } from "../components/ModelPicker.js";

const emptyState: DesktopState = { projects: [], conversations: [], active: null, browserChats: [], account: null, connected: false, models: [], promotionStatus: "loading", problem: null };
const emptyRoster: CrewRoster = { bots: [], teams: [] };
const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}`;
/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

export function CrewApp() {
  const [state, setState] = useState<DesktopState>(emptyState);
  const [roster, setRoster] = useState<CrewRoster>(emptyRoster);
  const [selected, setSelected] = useState<CrewChat | null>(null);
  const [cache, setCache] = useState<Record<string, Turn[]>>({});
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [unread, setUnread] = useState<Set<string>>(new Set());
  const [editing, setEditing] = useState<{ kind: "bot"; bot: CrewBot | null } | { kind: "team"; team: CrewTeam | null } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [signingIn, setSigningIn] = useState(false);
  const [checking, setChecking] = useState(true);
  const [completedRuns, setCompletedRuns] = useState(0);
  const connectors = useConnectors();
  const composer = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const selectedConversation = useRef<string | null>(null);
  const activeConversation = useRef<string | null>(null);
  const conversationId = chatConversation(roster, selected);
  selectedConversation.current = conversationId;
  const bot = selected?.kind === "bot" ? roster.bots.find((entry) => entry.id === selected.id) : undefined;
  const team = selected?.kind === "team" ? roster.teams.find((entry) => entry.id === selected.id) : undefined;
  const speaker = bot ?? roster.bots.find((entry) => entry.id === team?.leadId);
  const turns = conversationId ? cache[conversationId] ?? [] : [];
  const running = !!conversationId && state.active?.conversationId === conversationId;
  const review = connectors.review?.conversationId === conversationId ? connectors.review : null;
  const files = turns.flatMap((turn) => turn.events).findLast((event) => event.type === "files")?.files ?? [];
  const prompt = selected ? drafts[chatKey(selected)] ?? "" : "";
  const canSend = state.connected && !state.active && !busy && !signingIn && !!speaker;
  const defaultModel = state.models.find((model) => model.id === "experiential-large")?.id ?? state.models[0]?.id ?? "";
  const preview = useFilePreview(conversationId);

  const refresh = useCallback(async (refreshConnection = false) => {
    try {
      const [next, crew] = await Promise.all([window.desktop.state(refreshConnection), window.desktop.crew.roster()]);
      setState(next); setRoster(crew); activeConversation.current = next.active?.conversationId ?? null;
      setSelected((current) => current && (current.kind === "bot" ? crew.bots : crew.teams).some((entry) => entry.id === current.id) ? current
        : crew.teams[0] ? { kind: "team", id: crew.teams[0].id } : crew.bots[0] ? { kind: "bot", id: crew.bots[0].id } : null);
    } finally { setChecking(false); }
  }, []);
  useEffect(() => {
    const stop = window.desktop.onEvent((event) => {
      if (event.type === "connection-changed") void refresh().catch((failure) => setError(message(failure)));
      if (event.type === "events") setCache((current) => ({ ...current, [event.conversationId]: mergeTurns(current[event.conversationId] ?? [], [{ id: event.runId, index: event.index, events: event.events }]) }));
      if (event.type === "state") {
        const ended = activeConversation.current;
        activeConversation.current = event.active?.conversationId ?? null;
        if (!event.active && ended && ended !== selectedConversation.current) setUnread((set) => new Set(set).add(ended));
        setState((current) => ({ ...current, active: event.active }));
        if (!event.active) { setCompletedRuns((count) => count + 1); void refresh().catch((failure) => setError(message(failure))); }
      }
      if (event.type === "error") setError(event.message);
    });
    void refresh().catch((failure) => setError(message(failure)));
    return stop;
  }, [refresh]);
  useEffect(() => {
    if (!conversationId) return;
    let current = true;
    setUnread((set) => { if (!set.has(conversationId)) return set; const next = new Set(set); next.delete(conversationId); return next; });
    void window.desktop.history(conversationId).then((history) => {
      if (current) setCache((cached) => ({ ...cached, [conversationId]: mergeTurns(cached[conversationId] ?? [], history) }));
    }).catch((failure) => { if (current) setError(message(failure)); });
    return () => { current = false; };
  }, [conversationId]);
  useEffect(() => { bottom.current?.scrollIntoView({ block: "end" }); }, [turns]);

  function setPrompt(value: string) {
    if (selected) setDrafts((current) => ({ ...current, [chatKey(selected)]: value }));
  }
  async function send(skill?: SkillRef) {
    if (!selected || (!prompt.trim() && !skill) || !canSend) return;
    const chat = selected, text = prompt;
    setBusy(true); setError(null); setPrompt("");
    try { await window.desktop.crew.send(chat, text, skill); await refresh(); }
    catch (failure) { setDrafts((current) => ({ ...current, [chatKey(chat)]: text })); setError(message(failure)); }
    finally { setBusy(false); }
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

  const runningChat = state.active ? [...roster.bots, ...roster.teams].find((entry) => entry.conversationId === state.active?.conversationId) : undefined;
  const accountProps = { account: state.account, connected: state.connected, signingIn, switchDisabled: checking || !!state.active || busy,
    onLogin: () => void signIn(), onCancel: () => void window.desktop.cancelLogin(),
    onRefresh: () => void refresh(true).catch((failure) => setError(message(failure))),
    onOpenCredits: () => void window.desktop.openCredits().catch(() => setError("Could not open the Credits page in your browser.")) };
  const navigation = <>
    <div className="flex items-center gap-2 px-2 py-3"><BrandMark /><span className="text-[13px] font-semibold">exp-code</span><span className="text-[13px] text-muted">Crew</span></div>
    <CrewSidebar roster={roster} selected={selected} runningConversation={state.active?.conversationId ?? null} unread={unread}
      select={(chat) => { setSelected(chat); setError(null); }}
      newBot={() => setEditing({ kind: "bot", bot: null })}
      newTeam={() => roster.bots.length < 2 ? setError("Create at least two bots to form a team.") : setEditing({ kind: "team", team: null })} />
    {!signingIn && (state.connected || state.account) && <AccountUsagePanel key={state.account?.label} completedRuns={completedRuns}
      onOpen={() => void window.desktop.openCredits().catch(() => setError("Could not open the Credits page in your browser."))} />}
    <AccountMenu {...accountProps} />
  </>;
  const heading = <>
    <span className="shrink-0 text-[13px] text-muted">Crew</span>
    {(bot || team) && <><span aria-hidden="true" className="text-line-strong">/</span>
      {bot ? <BotAvatar bot={bot} size={22} /> : <TeamAvatar size={22} />}
      <span className="truncate text-[13px] font-semibold">{bot?.name ?? team?.name}</span>
      {bot?.role && <span className="truncate text-xs text-muted">{bot.role}</span>}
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
    : team ? <TeamProfile team={team} bots={roster.bots} files={files} canRun={canSend} launch={launch} openFile={preview.open}
      edit={() => setEditing({ kind: "team", team })} remove={() => void remove(() => window.desktop.crew.removeTeam(team.id))} />
    : <div className="workspace-pane"><p className="text-xs leading-5 text-muted">Choose a bot or a team to see its profile, skills and files.</p></div>;
  const signedOut = !state.connected && roster.bots.length === 0;
  return <ModelNames.Provider value={modelNamer(state.models)}>
    <DesktopLayout navigation={navigation} heading={heading} notices={notices} workspace={profile}>
      {signedOut ? <WelcomeScreen checking={checking} signingIn={signingIn} problem={state.problem} signIn={() => void signIn()} cancel={() => void window.desktop.cancelLogin()} retry={() => { setChecking(true); void refresh(true).catch((failure) => setError(message(failure))); }} />
        : !selected ? <CrewEmpty models={state.models} defaultModel={defaultModel} hasBots={roster.bots.length > 0} created={(chat) => saved(chat)} failed={(problem) => setError(problem)}
          newBot={() => setEditing({ kind: "bot", bot: null })} />
        : <>
          <div className="min-h-0 flex-1 overflow-y-auto px-7">
            <div className="mx-auto max-w-[760px] space-y-8 py-8">
              {!turns.length && <div className="mx-auto max-w-[560px] pt-[10vh] text-center">
                <div className="mb-5 flex justify-center">{bot ? <BotAvatar bot={bot} size={72} /> : <TeamAvatar size={72} />}</div>
                <h1 className="text-[26px] font-medium tracking-[-0.035em]">{bot ? `Say hi to ${bot.name}` : `${team?.name ?? "Team"} is ready`}</h1>
                <p className="mt-3 text-sm leading-6 text-muted">{bot ? `${bot.name} works on your computer in its own folder, on ${modelNamer(state.models)(bot.model)}.` : `${speaker?.name ?? "The lead"} reads your message and hands parts of the work to teammates, who work at the same time on their own models.`}</p>
              </div>}
              {turns.map((turn) => <CrewTurn key={turn.id} turn={turn} speaker={speaker} bots={roster.bots} running={state.active?.runId === turn.id} answer={setPrompt} />)}
              <div ref={bottom} />
            </div>
          </div>
          <div className="mx-auto w-full max-w-[816px] shrink-0 px-7 pb-5 pt-3">
            {!state.connected && <p className="mb-3 text-xs text-muted">{signingIn ? "Finish signing in in your browser." : state.problem ?? "Sign in to connect your bots to their models."}</p>}
            {state.active && !running && runningChat && <button className="mb-3 text-xs text-accent" onClick={() => setSelected("leadId" in runningChat ? { kind: "team", id: runningChat.id } : { kind: "bot", id: runningChat.id })}>
              {connectors.review?.conversationId === state.active.conversationId ? `Review a tool request from ${runningChat.name}` : `${runningChat.name} is working. Open the chat to stop or follow along.`}</button>}
            <ChatComposer inputRef={composer} value={prompt} onChange={setPrompt} onSubmit={() => void send()} running={running} onStop={() => void window.desktop.stop().catch((failure) => setError(message(failure)))}
              sendDisabled={!prompt.trim() || !canSend} placeholder={bot ? `Message ${bot.name}...` : `Message ${team?.name ?? "the team"}...`}
              above={review && <ToolReview key={review.id} review={review} focusComposer={() => composer.current?.focus({ preventScroll: true })} />}
              tools={<span className="truncate px-1 text-[11px] text-muted" title="Model">{team ? `Lead: ${speaker?.name ?? "none"} · ${speaker ? modelNamer(state.models)(speaker.model) : ""}` : bot ? modelNamer(state.models)(bot.model) : ""}</span>}
              status={review ? <span className="sr-only">Approval requested for {review.tool}</span> : busy ? "Starting..." : running ? `${speaker?.name ?? "The bot"} is working` : ""} />
          </div>
        </>}
    </DesktopLayout>
    <SettingsHost {...accountProps} connectors={connectors.rows} connectorProblem={connectors.problem} conversations={[]} onAction={async () => {}} />
    {editing?.kind === "bot" && <BotEditor bot={editing.bot} models={state.models} promotionStatus={state.promotionStatus} defaultModel={defaultModel}
      close={() => setEditing(null)} saved={(next) => saved({ kind: "bot", id: next.id })} />}
    {editing?.kind === "team" && <TeamEditor team={editing.team} bots={roster.bots} close={() => setEditing(null)} saved={(next) => saved({ kind: "team", id: next.id })} />}
    {preview.dialog}
  </ModelNames.Provider>;
}
