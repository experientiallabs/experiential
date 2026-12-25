import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { UnavailableConnectors } from "./components/connector-fixes.js";
import { ArrowUp, X } from "lucide-react";
import type { Conversation, DesktopState, DropEdge, FilePreview, FollowUp, SkillRef, Turn } from "../shared.js";
import { mergeTurns } from "./events.js";
import { DesktopLayout } from "./components/DesktopLayout.js";
import { ChatComposer } from "./components/ChatComposer.js";
import { ModelNames, ModelPicker, modelNamer } from "./components/ModelPicker.js";
import { ChatStarters } from "./components/ChatStarters.js";
import { TurnView } from "./components/TurnView.js";
import { BrandMark } from "./components/BrandMark.js";
import { ProjectList } from "./components/ProjectList.js";
import { AccountMenu } from "./components/AccountMenu.js";
import { AccountUsageCard } from "./components/AccountUsagePanel.js";
import { reconcileSelection, type View } from "./selection.js";
import { chatsDraft, useComposerDrafts } from "./composer-drafts.js";
import { useConnectors } from "./components/Connectors.js";
import { WelcomeScreen } from "./components/WelcomeScreen.js";
import { ClassicInstructions } from "./components/setup/ClassicInstructions.js";
import { ClassicSetupHost } from "./components/setup/ClassicSetupHost.js";
import { ImportExportSettings } from "./components/setup/ImportExportSettings.js";
import { WorkspacePanel } from "./components/WorkspacePanel.js";
import { useBackdropClose } from "./components/dialog-backdrop.js";
import { SettingsHost } from "./components/SettingsDialog.js";
import { QueueList } from "./crew/composer/pieces.js";
import { ApprovalCard, approvalTitle } from "./crew/chat/cards/ApprovalCard.js";
import { accountWords, settingsWords } from "./crew/settings-words.js";
import { useCrewUiWords } from "./crew/ui-words.js";
import { IconButton, UiText } from "./ui/index.js";
import { currentLocale, t } from "./crew/locales/use-locale.js";
import { enterIntent } from "./steering.js";
import { useHomeFacts } from "./home-facts.js";
import { homeCopy, type Starter } from "../home.js";
import { useClassicCloud } from "./crew/cloud/ClassicCloud.js";

const WRITING_TOOLS = new Set(["write", "edit"]);

/** Paths the agent wrote or edited successfully in this conversation's current folder, relative to it. */
function changedPaths(turns: Turn[], firstTurn: number, workspace: string | undefined): ReadonlySet<string> {
  const started = new Map<string, string>();
  const changed = new Set<string>();
  for (const turn of turns) {
    if (turn.index < firstTurn) continue;
    for (const event of turn.events) {
      if (event.type === "tool_start" && WRITING_TOOLS.has(event.name) && typeof event.args.path === "string") started.set(event.id, event.args.path);
      if (event.type === "tool_end" && !event.isError && started.has(event.id)) {
        const path = started.get(event.id)!;
        changed.add(workspace && path.startsWith(`${workspace}/`) ? path.slice(workspace.length + 1) : path.replace(/^\.\//, ""));
      }
    }
  }
  return changed;
}
const empty: DesktopState = { projects: [], conversations: [], active: [], queued: [], limit: 1, browserChats: [], account: null, connected: false, models: [], promotionStatus: "loading", problem: null };

export function App() {
  const [{ state, selection }, setView] = useState<View>({ state: empty, selection: null });
  const selectedId = typeof selection === "string" ? selection : null;
  const draft = typeof selection === "object" ? selection : null;
  const target = selection ?? chatsDraft;
  const connectors = useConnectors();
  // The shared ui layer and Crew's chat parts speak the window's language and name models as Crew does.
  const uiWords = useCrewUiWords();
  const drafts = useComposerDrafts();
  const prompt = drafts.read(target).text;
  const [cache, setCache] = useState<Record<string, Turn[]>>({});
  const [model, setModel] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [followUps, setFollowUps] = useState<FollowUp[]>([]);
  /** Messages sent into the running turn that the turn has not shown yet. */
  const [steering, setSteering] = useState<{ conversationId: string; text: string }[]>([]);
  const sending = useRef(false);
  const runCount = useRef(0);
  const [signingIn, setSigningIn] = useState(false);
  const [completedRuns, setCompletedRuns] = useState(0);
  const [checking, setChecking] = useState(true);
  const [preview, setPreview] = useState<FilePreview | null>(null);
  const [previewPath, setPreviewPath] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const scrolling = useRef<HTMLDivElement>(null);
  const follows = useRef(true);
  const navigation = useRef(0);
  const previewRequest = useRef(0);
  const refreshRequest = useRef(0);
  const threadRevision = useRef(0);
  const previewDialog = useRef<HTMLDialogElement>(null);
  const previewBackdrop = useBackdropClose(() => previewDialog.current?.close());
  const selected = state.conversations.find((item) => item.id === selectedId);
  // An open cloud session takes the conversation area; picking a local conversation closes it.
  const cloud = useClassicCloud(state.connected);
  const title = cloud.openId ? cloud.title : selected?.title ?? (draft ? t("classic.app.newConversation") : null);
  const inProject = selected ? !selected.temporary : !!draft?.project;
  const turns = selectedId ? cache[selectedId] ?? [] : [];
  // The classic app runs one conversation at a time; the host can run several for Crew.
  const activeRun = state.active[0] ?? null;
  const running = !!selectedId && state.active.some((run) => run.conversationId === selectedId);
  // Running, or waiting for the app's run slot: a message sent now waits for the turn.
  const working = running || (!!selectedId && state.queued.some((start) => start.conversationId === selectedId));
  const queued = followUps.filter((item) => item.conversationId === selectedId);
  const steeringHere = steering.filter((entry) => entry.conversationId === selectedId
    && !turns.some((turn) => turn.events.some((event) => event.type === "user_message" && event.text === entry.text)));
  const review = connectors.review;
  const chatReview = connectors.reviewFor(selectedId);
  const firstWorkspaceTurn = selected?.temporary ? selected.forkedFrom?.runCount ?? 0 : 0;
  const latestFiles = turns.flatMap((turn) => turn.index < firstWorkspaceTurn ? [] : turn.events).findLast((event) => event.type === "files");
  const files = latestFiles?.files ?? [];
  const changedFiles = changedPaths(turns, firstWorkspaceTurn, selected?.workspace);
  const namer = useMemo(() => modelNamer(state.models), [state.models]);
  const showChat = state.connected || state.conversations.length > 0 || !!draft;
  const canSend = state.connected && !!model && !activeRun && !busy && !signingIn;
  // The empty screen speaks to this person and this folder, from local facts the host reads.
  const folder = selected ? (selected.temporary ? null : selected.workspace) : draft?.project ?? null;
  const homeFacts = useHomeFacts(showChat && !turns.length ? { conversationId: selectedId, project: draft?.project ?? null } : null, `${state.account?.label ?? ""}:${completedRuns}`);
  const home = homeCopy(homeFacts ?? { firstName: null, recent: [], project: folder
    ? { name: folder.split(/[\\/]/).filter(Boolean).pop() ?? folder, branch: null, changes: null, tests: null, code: false, readme: true } : null }, new Date(), t, { temporary: !!selected?.temporary });

  const refresh = useCallback(async (refreshConnection = false) => {
    const request = ++refreshRequest.current;
    const revision = threadRevision.current;
    try {
      const next = await window.desktop.state(refreshConnection);
      if (request !== refreshRequest.current) return;
      const preserveThreads = revision !== threadRevision.current;
      setView((current) => reconcileSelection(current, preserveThreads
        ? { ...next, projects: current.state.projects, conversations: current.state.conversations } : next));
      setModel((id) => next.models.some((entry) => entry.id === id) ? id : next.models.find((entry) => entry.id === "experiential-large")?.id ?? next.models[0]?.id ?? "");
    } catch (failure) {
      if (request === refreshRequest.current) throw failure;
    } finally { if (request === refreshRequest.current) setChecking(false); }
  }, []);
  useEffect(() => {
    const unsubscribe = window.desktop.onEvent((event) => {
      if (event.type === "browser-chats") setView((current) => ({ ...current, state: { ...current.state, browserChats: event.chats } }));
      if (event.type === "connection-changed") void refresh().catch((failure: Error) => setError(failure.message));
      if (event.type === "events") setCache((current) => ({ ...current, [event.conversationId]: mergeTurns(current[event.conversationId] ?? [],
        [{ id: event.runId, index: event.index, events: event.events, ...event.retryOf ? { retryOf: event.retryOf } : {} }]) }));
      if (event.type === "state") {
        const ended = runCount.current > event.active.length;
        runCount.current = event.active.length;
        setView((current) => ({ ...current, state: { ...current.state, active: event.active, queued: event.queued, limit: event.limit } }));
        if (ended) {
          setSteering((current) => current.filter((entry) => event.active.some((run) => run.conversationId === entry.conversationId)));
          setCompletedRuns((count) => count + 1);
          void refresh().catch((failure: Error) => setError(failure.message));
        }
      }
      if (event.type === "follow-ups") setFollowUps(event.items);
      if (event.type === "error") setError(event.message);
    });
    void window.desktop.followUps.list().then(setFollowUps).catch(() => {});
    void refresh().catch((failure: Error) => setError(failure.message));
    return () => { refreshRequest.current += 1; unsubscribe(); };
  }, [refresh]);
  useEffect(() => {
    let currentThread = true;
    setPreview(null); setPreviewPath(null); previewRequest.current += 1; follows.current = true;
    if (!selectedId) return;
    void window.desktop.history(selectedId).then((history) => {
      if (currentThread) setCache((current) => ({ ...current, [selectedId]: mergeTurns(current[selectedId] ?? [], history) }));
    }).catch((failure: Error) => { if (currentThread) setError(failure.message); });
    return () => { currentThread = false; };
  }, [selectedId]);
  // The turn's ending (its Retry) mounts once the run stops, after its last events: follow that too.
  useEffect(() => { if (follows.current) bottom.current?.scrollIntoView({ block: "end" }); }, [turns, chatReview?.id, running]);
  useEffect(() => { if (previewPath) previewDialog.current?.showModal(); }, [previewPath]);

  function pickStarter(starter: Starter) {
    if ("conversationId" in starter) {
      const thread = state.conversations.find((entry) => entry.id === starter.conversationId);
      if (thread) selectConversation(thread);
      return;
    }
    updatePrompt(starter.prompt);
    composer.current?.focus();
  }
  function updatePrompt(value: string) {
    drafts.write(target, value);
    if (selection === null && value) setView((current) => ({ ...current, selection: chatsDraft }));
  }
  function selectConversation(conversation: Conversation) {
    cloud.close();
    navigation.current += 1;
    setView((current) => reconcileSelection({ ...current, selection: conversation.id }, current.state));
    setError(null);
  }
  async function openProject() {
    setError(null);
    try {
      const opened = await window.desktop.chooseWorkspace();
      if (!opened) return null;
      const { workspace, latest } = opened;
      navigation.current += 1;
      threadRevision.current += 1;
      setView(({ state }) => ({
        selection: latest?.id ?? { project: workspace },
        state: { ...state, projects: state.projects.includes(workspace) ? state.projects : [...state.projects, workspace],
          conversations: latest ? [latest, ...state.conversations.filter((thread) => thread.id !== latest.id)] : state.conversations }
      }));
      return workspace;
    } catch (failure) { setError((failure as Error).message); return null; }
  }
  function newConversation(project?: string) {
    cloud.close();
    navigation.current += 1;
    setView((current) => ({ ...current, selection: { project: project ?? null } }));
    setError(null);
  }
  /**
   * Enter in the box: sends into the running turn while one runs (the shared steering keys), queues
   * while the turn is still starting, and sends a new turn otherwise.
   */
  function submit() {
    switch (enterIntent(working, running)) {
      case "steer": return void steer();
      case "queue": return void queue();
      case "send": return void send();
    }
  }
  async function steer() {
    const text = prompt.trim();
    if (!text || !selectedId) return;
    const id = selectedId;
    drafts.write(target, "");
    setError(null); follows.current = true;
    setSteering((current) => [...current, { conversationId: id, text }]);
    try {
      // The turn ended before the message arrived: it starts as the next turn instead.
      if (!await window.desktop.steer(id, text)) {
        setSteering((current) => current.filter((entry) => entry.text !== text || entry.conversationId !== id));
        await window.desktop.followUps.add(id, text, model);
      }
    } catch (failure) {
      setSteering((current) => current.filter((entry) => entry.text !== text || entry.conversationId !== id));
      if (!drafts.read(target).text) drafts.write(target, prompt);
      setError((failure as Error).message);
    }
  }
  async function queue() {
    const text = prompt.trim();
    if (!text || !selectedId || !model) return;
    drafts.write(target, "");
    setError(null);
    try { await window.desktop.followUps.add(selectedId, text, model); }
    catch (failure) {
      if (!drafts.read(target).text) drafts.write(target, prompt);
      setError((failure as Error).message);
    }
  }
  const retrying = useRef(false);
  /** Retry on a failed latest turn: the host runs its message again (on `model` when one is chosen), at most once at a time. */
  function retry(model?: string) {
    if (!selectedId || retrying.current) return;
    retrying.current = true;
    setError(null); follows.current = true;
    void window.desktop.retry(selectedId, model).catch((failure: Error) => setError(failure.message)).finally(() => { retrying.current = false; });
  }
  const followUpAction = (action: Promise<void>) => void action.catch((failure: Error) => setError(failure.message));
  async function send(skill?: SkillRef) {
    if ((!prompt.trim() && !skill) || !canSend || sending.current) return;
    sending.current = true;
    const startedAt = navigation.current;
    // Keep the submitted draft on disk until the host accepts it.
    const cleared = drafts.write(target, "", false);
    setBusy(true); setError(null); follows.current = true;
    try {
      const conversation = await window.desktop.send(target, prompt, model, skill);
      const next = drafts.read(target);
      const follow = startedAt === navigation.current;
      if (typeof target !== "string" && follow && next.text) drafts.write(conversation.id, next.text);
      if (next === cleared || (typeof target !== "string" && follow)) drafts.write(target, "");
      threadRevision.current += 1;
      setView((current) => ({
        selection: follow ? conversation.id : current.selection,
        state: { ...current.state, conversations: [conversation, ...current.state.conversations.filter((thread) => thread.id !== conversation.id)] }
      }));
      await refresh();
    } catch (failure) {
      if (drafts.read(target) === cleared) drafts.write(target, prompt);
      setError((failure as Error).message);
    } finally { sending.current = false; setBusy(false); }
  }
  async function signIn() {
    setSigningIn(true); setError(null);
    try { await window.desktop.login(); await refresh(true); }
    catch (failure) { setError((failure as Error).message); }
    finally { setSigningIn(false); }
  }
  async function changeConversation(thread: Conversation, action: "fork" | "refresh-connectors" | "archive" | "restore" | "delete") {
    setError(null);
    try {
      if (action === "refresh-connectors") {
        const updated = await window.desktop.refreshConnectors(thread.id);
        threadRevision.current += 1;
        setView(current => ({ ...current, state: { ...current.state, conversations: current.state.conversations.map(item =>
          item.id === updated.id ? { ...item, connectors: updated.connectors } : item) } }));
        return;
      }
      if (action === "fork") {
        const requestedAt = ++navigation.current;
        const fork = await window.desktop.forkConversation(thread.id);
        threadRevision.current += 1;
        setView((current) => ({
          selection: navigation.current === requestedAt ? fork.id : current.selection,
          state: { ...current.state, conversations: [fork, ...current.state.conversations.filter((item) => item.id !== fork.id)] },
        }));
        return;
      }
      if (action === "delete") {
        if (!await window.desktop.deleteConversation(thread.id)) return;
        setCache((current) => { const next = { ...current }; delete next[thread.id]; return next; });
      } else {
        await window.desktop.setArchived(thread.id, action === "archive");
      }
      threadRevision.current += 1;
      setView((current) => reconcileSelection(current, { ...current.state, conversations: action === "delete"
        ? current.state.conversations.filter((item) => item.id !== thread.id)
        : current.state.conversations.map((item) => item.id === thread.id ? { ...item, archived: action === "archive" } : item) }));
    } catch (failure) {
      setError((failure as Error).message);
      void refresh().catch(() => {});
    }
  }
  async function moveConversation(id: string, targetId: string, edge: DropEdge) {
    setError(null);
    try {
      const order = await window.desktop.moveConversation(id, targetId, edge);
      const positions = new Map(order.map((threadId, index) => [threadId, index]));
      threadRevision.current += 1;
      setView((current) => ({ ...current, state: { ...current.state, conversations: current.state.conversations.map((thread) =>
        positions.has(thread.id) ? { ...thread, sidebarPosition: positions.get(thread.id)! } : thread) } }));
    } catch (failure) { setError((failure as Error).message); }
  }
  async function openFile(path: string) {
    if (!selectedId) return;
    const request = ++previewRequest.current;
    setPreviewPath(path); setPreview(null); setPreviewError(null);
    try { const file = await window.desktop.preview(selectedId, path); if (request === previewRequest.current) setPreview(file); }
    catch (failure) { if (request === previewRequest.current) setPreviewError((failure as Error).message); }
  }
  const accountProps = { account: state.account, connected: state.connected, signingIn, switchDisabled: checking || !!activeRun || busy,
    onLogin: () => void signIn(), onCancel: () => void window.desktop.cancelLogin(),
    onRefresh: () => void refresh(true).catch((failure: Error) => setError(failure.message)),
    onOpenCredits: () => void window.desktop.openCredits().catch(() => setError(t("classic.app.creditsFailed"))), text: accountWords() };
  const sidebarContent = <>
    <div className="flex items-center gap-2 px-2 py-3"><BrandMark /><span className="text-[13px] font-semibold">Exp Desktop</span></div>
    <ProjectList projects={state.projects} conversations={state.conversations} connectors={connectors.rows} selectedId={cloud.openId ? null : selectedId} draft={draft} runningId={activeRun?.conversationId}
      onOpen={openProject} onCreate={newConversation} onFocusDraft={() => composer.current?.focus()} onSelect={selectConversation} onAction={changeConversation} onMove={moveConversation} after={cloud.sidebar} />
    {/* One account row, as in Crew; credits and the daily plan show on its hover. */}
    <AccountMenu {...accountProps} peek={!signingIn && (state.connected || state.account) ? (open) => <AccountUsageCard key={state.account?.label} open={open}
      completedRuns={completedRuns} text={accountProps.text} locale={currentLocale()} onOpen={accountProps.onOpenCredits} /> : undefined} />
  </>;
  const heading = <>
    <span className="shrink-0 text-[13px] text-muted">Exp Desktop</span>
    {title && <><span aria-hidden="true" className="text-line-strong">/</span><span className="truncate text-[13px] font-semibold" title={title}>{title}</span></>}
  </>;
  const notices = <>
    {selectedId && state.browserChats.includes(selectedId) && <div className="mx-6 mt-3 flex items-center gap-3 text-sm">
      <span role="status" className="text-muted">{t("classic.app.browserShared")}</span>
      <button className="button" onClick={() => void window.desktop.takeBrowserControl(selectedId).catch((failure: Error) => setError(failure.message))}>{t("classic.app.takeControl")}</button>
    </div>}
    {error && <div role="alert" className="mx-6 mt-4 flex items-start gap-3 rounded-surface border border-danger/20 p-3 text-sm text-danger"><span>{error}</span><button className="ms-auto" aria-label={t("classic.app.dismissError")} onClick={() => setError(null)}><X size={16} /></button></div>}
    <UnavailableConnectors reconnected={async (conversationId) => { if (conversationId) await window.desktop.refreshConnectors(conversationId); await refresh(); }} />
    {state.connected && state.problem && <p role="alert" className="mx-6 mt-4 text-sm text-muted">{state.problem}</p>}
  </>;
  const workspacePanel = <WorkspacePanel id={selectedId} files={files} changed={changedFiles} live={running}
    openFile={(path) => void openFile(path)} canRun={canSend} launch={(skill) => void send(skill)} />;
  return <UiText.Provider value={uiWords}><ModelNames.Provider value={namer}>
    <DesktopLayout navigation={sidebarContent} heading={heading} notices={notices} workspace={cloud.openId ? null : workspacePanel}>
      {cloud.chat ?? (!showChat ? <WelcomeScreen checking={checking} signingIn={signingIn} problem={state.problem} signIn={() => void signIn()} cancel={() => void window.desktop.cancelLogin()} retry={() => { setChecking(true); void refresh(true).catch((failure: Error) => setError(failure.message)); }} /> : <>
          <div ref={scrolling} className="min-h-0 flex-1 overflow-y-auto px-7" onScroll={() => { const node = scrolling.current; if (node) follows.current = node.scrollHeight - node.scrollTop - node.clientHeight < 100; }}>
            <div className={turns.length ? "mx-auto max-w-[760px] py-8" : "mx-auto flex min-h-full max-w-[760px] flex-col justify-end py-8"}>
              {!turns.length ? <div className="w-full pb-6" data-testid="home" aria-busy={homeFacts === undefined}>
                <BrandMark className="mb-4 h-8 w-8" />
                {/* Held invisible for the moment the facts take, so the words do not change under the reader. */}
                <div className={homeFacts === undefined ? "invisible" : "home-reveal"}>
                  <h1 className="text-title font-semibold tracking-[-0.02em]">{home.headline}</h1>
                  {home.subline && <p className="mt-1 truncate text-body text-muted" title={home.subline}>{home.subline}</p>}
                  {state.connected && <div className="mt-6"><ChatStarters starters={home.starters} onPick={pickStarter} /></div>}
                </div>
              </div> : <div className="space-y-10">{turns.map((turn, index) => <TurnView key={turn.id} turn={turn} running={activeRun?.runId === turn.id} awaitingApproval={!!chatReview && activeRun?.runId === turn.id} answer={updatePrompt}
                modelName={namer} latest={index === turns.length - 1 && !working} models={state.models} retry={() => retry()}
                switchModel={(id) => { setModel(id); retry(id); }} openCredits={accountProps.onOpenCredits} />)}</div>}
              {/* A waiting approval sits in the conversation, under the turn that asked, as in Crew; the message box stays open (typing steers). */}
              {chatReview && <div className="mt-4"><ApprovalCard key={chatReview.id} review={chatReview} botName="Exp Desktop"
                position={{ index: 1, count: connectors.reviews.filter((entry) => entry.conversationId === selectedId).length }}
                focusComposer={() => composer.current?.focus({ preventScroll: true })} decide={(decision) => window.desktop.decideTool(chatReview.id, decision)} /></div>}
              <div ref={bottom} />
            </div>
          </div>
          <div className="mx-auto w-full max-w-[816px] shrink-0 px-7 pb-5 pt-3">
            {!state.connected && <p className="mb-3 text-xs text-muted">{signingIn ? t("classic.app.finishSignIn") : state.problem ?? t("classic.app.signInToConnect")}</p>}
            {activeRun && !running && <button className="mb-3 text-xs text-accent" onClick={() => {
              navigation.current += 1;
              setView((current) => ({ ...current, selection: current.state.active[0]?.conversationId ?? current.selection }));
            }}>{review?.conversationId === activeRun.conversationId ? t("classic.app.reviewRequest", { title: review.conversationTitle }) : t("classic.app.otherRunning")}</button>}
            <ChatComposer inputRef={composer} value={prompt} onChange={updatePrompt} onSubmit={submit} running={running}
              onQueue={working ? () => void queue() : undefined}
              onStop={() => { if (selectedId) void window.desktop.stop(selectedId).catch((failure: Error) => setError(failure.message)); }}
              sendDisabled={!prompt.trim() || !state.connected || !model || (!!activeRun && !working) || busy || signingIn}
              placeholder={running ? t("chatui.composer.workingSteer", { name: "Exp Desktop" }) : working ? t("chatui.composer.workingQueue", { name: "Exp Desktop" }) : inProject ? t("classic.app.placeholderProject") : t("classic.app.placeholderChat")}
              runningAction={<IconButton size={32} className="composer-send" label={t("chatui.composer.steerHint")} title={t("chatui.composer.sendsSteer")} disabled={!prompt.trim()} onClick={submit}
                icon={<ArrowUp aria-hidden size={16} strokeWidth={2.2} />} />}
              inside={selectedId && queued.length > 0 && <QueueList queue={{ items: queued.map((item) => ({ ...item, attachments: [] })), paused: queued.some((item) => item.reason === "stopped") }} running={running}
                edit={(id) => { const item = queued.find((entry) => entry.id === id); if (!item) return;
                  followUpAction(window.desktop.followUps.remove(id).then(() => { updatePrompt(prompt ? `${prompt}\n${item.text}` : item.text); composer.current?.focus(); })); }}
                remove={(id) => followUpAction(window.desktop.followUps.remove(id))}
                steer={(id) => followUpAction(window.desktop.followUps.steer(id))}
                resume={() => followUpAction(window.desktop.followUps.resume(selectedId))}
                retry={() => followUpAction(window.desktop.followUps.resume(selectedId))}
                reason={(item) => item.reason === "failed" ? t("queue.failed", { problem: item.problem?.trim() || "?" }) : null} />}
              tools={<ModelPicker variant="chip" side="above" models={state.models} promotionStatus={state.promotionStatus} value={model} onChange={setModel} disabled={!state.connected || signingIn || !!activeRun || busy} />}
              // The message box stays quiet: what the turn is doing shows in the transcript and the send slot; screen readers still hear it.
              status={<span className="sr-only">{chatReview ? `${t("chatui.approval.label")}: ${approvalTitle(chatReview)}` : busy ? t("classic.app.starting") : steeringHere.length ? t("classic.app.steering") : running ? t("classic.app.workingLocally") : ""}</span>} />
          </div>
      </>)}
    </DesktopLayout>
    {cloud.dialog}
    <SettingsHost {...accountProps} connectors={connectors.rows} connectorProblem={connectors.problem} conversations={state.conversations} onAction={changeConversation} words={settingsWords()}
      extraSections={[
        { id: "personalization", label: t("setup.instructions.section"), render: () => <ClassicInstructions />, rows: [t("setup.instructions.title")] },
        { id: "setup", label: t("setup.section"), render: () => <ImportExportSettings memory={false} restart />, rows: [t("setup.settings.import"), t("setup.settings.export"), t("setup.settings.restart")] },
      ]} />
    <ClassicSetupHost signedIn={showChat} />
    {previewPath && <dialog ref={previewDialog} aria-label={t("classic.app.preview", { path: previewPath })} className="preview-modal" {...previewBackdrop} onClose={() => { setPreviewPath(null); previewRequest.current += 1; }}>
      <header className="flex items-center gap-3 border-b border-line p-4"><span className="min-w-0 flex-1 truncate text-sm font-medium">{previewPath}</span><button className="button" onClick={() => { if (selectedId) void window.desktop.reveal(selectedId, previewPath).catch((failure: Error) => setPreviewError(failure.message)); }}>{t("classic.app.showInFolder")}</button><button aria-label={t("classic.app.closePreview")} className="icon-button" onClick={() => { setPreviewPath(null); previewRequest.current += 1; }}><X size={18} /></button></header>
      <div className="min-h-0 flex-1 overflow-auto p-5">{previewError ? <p role="alert" className="text-sm text-muted">{previewError}</p> : preview?.image ? <img className="mx-auto max-h-full max-w-full" src={preview.image} alt={preview.path} /> : preview?.text !== undefined ? <pre className="whitespace-pre-wrap break-words text-xs leading-6">{preview.text}</pre> : <p className="text-sm text-muted">{t("classic.app.loadingPreview")}</p>}</div>
    </dialog>}
  </ModelNames.Provider></UiText.Provider>;
}
