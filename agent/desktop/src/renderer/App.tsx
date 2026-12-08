import { useCallback, useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { ConnectorSelection, Conversation, DesktopState, DropEdge, FilePreview, SkillRef, Turn } from "../shared.js";
import { mergeTurns } from "./events.js";
import { DesktopLayout } from "./components/DesktopLayout.js";
import { ChatComposer } from "./components/ChatComposer.js";
import { ModelPicker } from "./components/ModelPicker.js";
import { ChatStarters } from "./components/ChatStarters.js";
import { TurnView } from "./components/TurnView.js";
import { BrandMark } from "./components/BrandMark.js";
import { ProjectList } from "./components/ProjectList.js";
import { AccountMenu } from "./components/AccountMenu.js";
import { AccountUsagePanel } from "./components/AccountUsagePanel.js";
import { reconcileSelection, type View } from "./selection.js";
import { chatsDraft, keyFor, useComposerDrafts } from "./composer-drafts.js";
import { ChatConnectors, useConnectors, ToolReview } from "./components/Connectors.js";
import { WelcomeScreen } from "./components/WelcomeScreen.js";
import { WorkspacePanel } from "./components/WorkspacePanel.js";

const STARTERS = ["Explain how this project is organized", "Find and fix a failing test", "Review recent changes for bugs", "Help me build something new"];
const empty: DesktopState = { projects: [], conversations: [], active: null, browserChats: [], account: null, connected: false, models: [], promotionStatus: "loading", problem: null };

export function App() {
  const [{ state, selection }, setView] = useState<View>({ state: empty, selection: null });
  const selectedId = typeof selection === "string" ? selection : null;
  const draft = typeof selection === "object" ? selection : null;
  const target = selection ?? chatsDraft;
  const connectors = useConnectors();
  const [chatTools, setChatTools] = useState<Record<string, ConnectorSelection[]>>({});
  const selectedTools = (chatTools[keyFor(target)] ?? []).filter(choice => connectors.rows.some(row => row.id === choice.id && row.connectionId === choice.connectionId));
  const drafts = useComposerDrafts();
  const prompt = drafts.read(target).text;
  const [cache, setCache] = useState<Record<string, Turn[]>>({});
  const [model, setModel] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const sending = useRef(false);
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
  const selected = state.conversations.find((item) => item.id === selectedId);
  const title = selected?.title ?? (draft ? "New conversation" : null);
  const inProject = selected ? !selected.temporary : !!draft?.project;
  const turns = selectedId ? cache[selectedId] ?? [] : [];
  const running = state.active?.conversationId === selectedId;
  const review = connectors.review;
  const chatReview = review?.conversationId === selectedId ? review : null;
  const firstWorkspaceTurn = selected?.temporary ? selected.forkedFrom?.runCount ?? 0 : 0;
  const latestFiles = turns.flatMap((turn) => turn.index < firstWorkspaceTurn ? [] : turn.events).findLast((event) => event.type === "files");
  const files = latestFiles?.files ?? [];
  const showChat = state.connected || state.conversations.length > 0 || !!draft;
  const canSend = state.connected && !!model && !state.active && !busy && !signingIn;

  const refresh = useCallback(async (refreshConnection = false) => {
    const request = ++refreshRequest.current;
    const revision = threadRevision.current;
    try {
      const next = await window.desktop.state(refreshConnection);
      if (request !== refreshRequest.current) return;
      const preserveThreads = revision !== threadRevision.current;
      setView((current) => reconcileSelection(current, preserveThreads
        ? { ...next, projects: current.state.projects, conversations: current.state.conversations } : next));
      setModel((id) => next.models.some((entry) => entry.id === id) ? id : next.models.find((entry) => entry.id === "experiential-large-model")?.id ?? next.models[0]?.id ?? "");
    } catch (failure) {
      if (request === refreshRequest.current) throw failure;
    } finally { if (request === refreshRequest.current) setChecking(false); }
  }, []);
  useEffect(() => {
    const unsubscribe = window.desktop.onEvent((event) => {
      if (event.type === "browser-chats") setView((current) => ({ ...current, state: { ...current.state, browserChats: event.chats } }));
      if (event.type === "connection-changed") void refresh().catch((failure: Error) => setError(failure.message));
      if (event.type === "events") setCache((current) => ({ ...current, [event.conversationId]: mergeTurns(current[event.conversationId] ?? [], [{ id: event.runId, index: event.index, events: event.events }]) }));
      if (event.type === "state") {
        setView((current) => ({ ...current, state: { ...current.state, active: event.active } }));
        if (!event.active) {
          setCompletedRuns((count) => count + 1);
          void refresh().catch((failure: Error) => setError(failure.message));
        }
      }
      if (event.type === "error") setError(event.message);
    });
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
  useEffect(() => { if (follows.current) bottom.current?.scrollIntoView({ block: "end" }); }, [turns]);
  useEffect(() => { if (previewPath) previewDialog.current?.showModal(); }, [previewPath]);

  function updatePrompt(value: string) {
    drafts.write(target, value);
    if (selection === null && value) setView((current) => ({ ...current, selection: chatsDraft }));
  }
  function selectConversation(conversation: Conversation) {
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
    navigation.current += 1;
    setView((current) => ({ ...current, selection: { project: project ?? null } }));
    setError(null);
  }
  async function send(skill?: SkillRef) {
    if ((!prompt.trim() && !skill) || !canSend || sending.current) return;
    sending.current = true;
    const startedAt = navigation.current;
    // Keep the submitted draft on disk until the host accepts it.
    const cleared = drafts.write(target, "", false);
    setBusy(true); setError(null); follows.current = true;
    try {
      const conversation = await window.desktop.send(target, prompt, model, skill, selectedTools);
      if (typeof target !== "string" && selectedTools.length) {
        setChatTools(current => ({ ...current, [keyFor(target)]: [], [keyFor(conversation.id)]: selectedTools }));
      }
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
    try { await window.desktop.login(); setChatTools({}); await refresh(true); }
    catch (failure) { setError((failure as Error).message); }
    finally { setSigningIn(false); }
  }
  async function changeConversation(thread: Conversation, action: "fork" | "archive" | "restore" | "delete") {
    setError(null);
    try {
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
  const sidebarContent = <>
    <div className="flex items-center gap-2 px-2 py-3"><BrandMark /><span className="text-[13px] font-semibold">Experiential</span></div>
    <ProjectList projects={state.projects} conversations={state.conversations} selectedId={selectedId} draft={draft} runningId={state.active?.conversationId}
      onOpen={openProject} onCreate={newConversation} onFocusDraft={() => composer.current?.focus()} onSelect={selectConversation} onAction={changeConversation} onMove={moveConversation} />
    {!signingIn && (state.connected || state.account) &&
      <AccountUsagePanel key={state.account?.label} completedRuns={completedRuns}
        onOpen={() => void window.desktop.openCredits().catch(() => setError("Could not open the Credits page in your browser."))} />}
    <AccountMenu account={state.account} connected={state.connected} signingIn={signingIn} switchDisabled={checking || !!state.active || busy}
      connectors={connectors.rows} connectorProblem={connectors.problem}
      conversations={state.conversations} onLogin={() => void signIn()} onCancel={() => void window.desktop.cancelLogin()}
      onRefresh={() => void refresh(true).catch((failure: Error) => setError(failure.message))} onAction={changeConversation} />
  </>;
  const heading = <>
    <span className="shrink-0 text-[13px] text-muted">EXP Code</span>
    {title && <><span aria-hidden="true" className="text-line-strong">/</span><span className="truncate text-[13px] font-semibold" title={title}>{title}</span></>}
  </>;
  const notices = <>
    {selectedId && state.browserChats.includes(selectedId) && <div className="mx-6 mt-3 flex items-center gap-3 text-sm">
      <span role="status" className="text-muted">Browser shared with this chat</span>
      <button className="button" onClick={() => void window.desktop.takeBrowserControl(selectedId).catch((failure: Error) => setError(failure.message))}>Take control</button>
    </div>}
    {error && <div role="alert" className="mx-6 mt-4 flex items-start gap-3 rounded-xl border border-danger/20 p-3 text-sm text-danger"><span>{error}</span><button className="ml-auto" aria-label="Dismiss error" onClick={() => setError(null)}><X size={16} /></button></div>}
    {state.connected && state.problem && <p role="alert" className="mx-6 mt-4 text-sm text-muted">{state.problem}</p>}
  </>;
  const workspacePanel = <WorkspacePanel id={selectedId} files={files}
    openFile={(path) => void openFile(path)} canRun={canSend} launch={(skill) => void send(skill)} />;
  return <>
    <DesktopLayout navigation={sidebarContent} heading={heading} notices={notices} workspace={workspacePanel}>
      {!showChat ? <WelcomeScreen checking={checking} signingIn={signingIn} problem={state.problem} signIn={() => void signIn()} cancel={() => void window.desktop.cancelLogin()} retry={() => { setChecking(true); void refresh(true).catch((failure: Error) => setError(failure.message)); }} /> : <>
          <div ref={scrolling} className="min-h-0 flex-1 overflow-y-auto px-7" onScroll={() => { const node = scrolling.current; if (node) follows.current = node.scrollHeight - node.scrollTop - node.clientHeight < 100; }}>
            <div className="mx-auto max-w-[760px] space-y-10 py-8">
              {!turns.length ? <div className="mx-auto max-w-[610px] pb-8 pt-[12vh]">
                <BrandMark className="mb-6 h-11 w-11" /><h1 className="text-[30px] font-medium tracking-[-0.035em]">What are we working on?</h1>
                <p className="mb-8 mt-3 text-[15px] leading-7 text-muted">{inProject ? "EXP Code works directly in this project folder on your computer." : selected?.temporary ? "This chat has its own temporary folder. Save files you want to keep before your computer clears temporary storage." : "Send a message to start in a temporary folder, or add a project from the sidebar to work with its files."}</p>
                {(selected || draft) && <ChatStarters starters={STARTERS} onPick={updatePrompt} />}
                {(selected || draft) && <p className="mt-5 text-xs leading-5 text-muted">Local commands run with your user permissions. Commands can access files outside the working directory. Model requests use the remote Experiential gateway.</p>}
              </div> : turns.map((turn) => <TurnView key={turn.id} turn={turn} running={state.active?.runId === turn.id} answer={updatePrompt} />)}
              <div ref={bottom} />
            </div>
          </div>
          <div className="mx-auto w-full max-w-[816px] shrink-0 px-7 pb-5 pt-3">
            {!state.connected && <p className="mb-3 text-xs text-muted">{signingIn ? "Finish signing in in your browser." : state.problem ?? "Sign in to connect to your models."}</p>}
            {state.active && !running && <button className="mb-3 text-xs text-accent" onClick={() => {
              navigation.current += 1;
              setView((current) => ({ ...current, selection: current.state.active?.conversationId ?? current.selection }));
            }}>{review?.conversationId === state.active.conversationId ? `Review a tool request in “${review.conversationTitle}”` : "A conversation is running. Open it to stop or follow its progress."}</button>}
            <ChatComposer inputRef={composer} value={prompt} onChange={updatePrompt} onSubmit={() => void send()} running={running} onStop={() => void window.desktop.stop().catch((failure: Error) => setError(failure.message))} sendDisabled={!prompt.trim() || !state.connected || !model || !!state.active || busy || signingIn} placeholder={inProject ? "Ask EXP Code to work in this folder..." : "Message EXP Code..."}
              above={chatReview && <ToolReview key={chatReview.id} review={chatReview} focusComposer={() => composer.current?.focus({ preventScroll: true })} />}
              tools={<><ModelPicker models={state.models} promotionStatus={state.promotionStatus} value={model} onChange={setModel} disabled={!state.connected || signingIn || !!state.active || busy} />
                <ChatConnectors rows={connectors.rows} value={selectedTools.map(tool => tool.id)} disabled={signingIn || !!state.active || busy}
                  change={ids => {
                    const choices = connectors.rows.flatMap(row => ids.includes(row.id) && row.connectionId ? [{ id: row.id, connectionId: row.connectionId }] : []);
                    setChatTools(current => ({ ...current, [keyFor(target)]: choices }));
                  }} /></>}
              status={chatReview ? <span className="sr-only">Approval requested for {chatReview.tool}</span> : busy ? "Starting..." : running ? "Working locally" : ""} />
            <p className="mt-2.5 text-center text-[10px] text-muted">Conversations are saved on this computer. Review changes before using them.</p>
          </div>
      </>}
    </DesktopLayout>
    {previewPath && <dialog ref={previewDialog} aria-label={`Preview ${previewPath}`} className="preview-modal" onClose={() => { setPreviewPath(null); previewRequest.current += 1; }}>
      <header className="flex items-center gap-3 border-b border-line p-4"><span className="min-w-0 flex-1 truncate text-sm font-medium">{previewPath}</span><button className="button" onClick={() => { if (selectedId) void window.desktop.reveal(selectedId, previewPath).catch((failure: Error) => setPreviewError(failure.message)); }}>Show in folder</button><button aria-label="Close preview" className="icon-button" onClick={() => { setPreviewPath(null); previewRequest.current += 1; }}><X size={18} /></button></header>
      <div className="min-h-0 flex-1 overflow-auto p-5">{previewError ? <p role="alert" className="text-sm text-muted">{previewError}</p> : preview?.image ? <img className="mx-auto max-h-full max-w-full" src={preview.image} alt={preview.path} /> : preview?.text !== undefined ? <pre className="whitespace-pre-wrap break-words text-xs leading-6">{preview.text}</pre> : <p className="text-sm text-muted">Loading preview...</p>}</div>
    </dialog>}
  </>;
}
