import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { FileText, FolderOpen, PanelRightClose, PanelRightOpen, X } from "lucide-react";
import type { Conversation, DesktopState, FilePreview, Turn } from "../shared.js";
import { mergeTurns } from "./events.js";
import { ChatComposer } from "./components/ChatComposer.js";
import { ModelPicker } from "./components/ModelPicker.js";
import { ChatStarters } from "./components/ChatStarters.js";
import { TurnView } from "./components/TurnView.js";
import { BrandMark } from "./components/BrandMark.js";
import { ProjectList } from "./components/ProjectList.js";
import { AccountMenu } from "./components/AccountMenu.js";
import { AccountUsagePanel } from "./components/AccountUsagePanel.js";
import { reconcileSelection } from "./selection.js";
import { WelcomeScreen } from "./components/WelcomeScreen.js";

const STARTERS = ["Explain how this project is organized", "Find and fix a failing test", "Review recent changes for bugs", "Help me build something new"];
const empty: DesktopState = { projects: [], conversations: [], active: null, account: null, connected: false, models: [], problem: null };

export function App() {
  const [{ state, selectedId }, setView] = useState({ state: empty, selectedId: null as string | null });
  const [cache, setCache] = useState<Record<string, Turn[]>>({});
  const [prompt, setPrompt] = useState("");
  const [model, setModel] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const sendingId = useRef<string | null>(null);
  const [signingIn, setSigningIn] = useState(false);
  const [completedRuns, setCompletedRuns] = useState(0);
  const [checking, setChecking] = useState(true);
  const [filesOpen, setFilesOpen] = useState(false);
  const [preview, setPreview] = useState<FilePreview | null>(null);
  const [previewPath, setPreviewPath] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const scrolling = useRef<HTMLDivElement>(null);
  const follows = useRef(true);
  const promptRevision = useRef(0);
  const previewRequest = useRef(0);
  const refreshRequest = useRef(0);
  const threadRevision = useRef(0);
  const previousSelection = useRef<string | null>(null);
  const previewDialog = useRef<HTMLDialogElement>(null);
  const selected = state.conversations.find((item) => item.id === selectedId);
  const turns = selectedId ? cache[selectedId] ?? [] : [];
  const running = state.active?.conversationId === selectedId;
  const latestFiles = turns.flatMap((turn) => turn.events).findLast((event) => event.type === "files");
  const files = latestFiles?.files ?? [];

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
  useLayoutEffect(() => {
    if (previousSelection.current !== null) { promptRevision.current += 1; setPrompt(""); }
    previousSelection.current = selectedId;
  }, [selectedId]);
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
    promptRevision.current += 1;
    setPrompt(value);
  }
  function selectConversation(conversation: Conversation) {
    setView((current) => reconcileSelection({ ...current, selectedId: conversation.id }, current.state));
    setError(null);
  }
  function addConversation(conversation: Conversation, selectIfEmpty = false) {
    threadRevision.current += 1;
    setView(({ state: current, selectedId: previous }) => ({
      selectedId: selectIfEmpty ? previous ?? conversation.id : conversation.id,
      state: { ...current,
        projects: conversation.temporary || current.projects.includes(conversation.workspace) ? current.projects : [...current.projects, conversation.workspace],
        conversations: [conversation, ...current.conversations.filter((item) => item.id !== conversation.id)]
      }
    }));
  }
  async function openConversation(request: Promise<Conversation | null>) {
    setError(null);
    try {
      const conversation = await request;
      if (conversation) addConversation(conversation);
      return conversation?.workspace ?? null;
    } catch (failure) { setError((failure as Error).message); return null; }
  }
  function newConversation(project?: string) {
    void openConversation(window.desktop.newConversation(project, { selectedId, sendingId: sendingId.current }));
  }
  async function send() {
    if (!prompt.trim() || !state.connected || !model || state.active || busy || signingIn) return;
    const submittedRevision = promptRevision.current;
    setBusy(true); setError(null); follows.current = true;
    try {
      const conversation = selected ?? await window.desktop.newConversation();
      if (!selected) addConversation(conversation, true);
      sendingId.current = conversation.id;
      await window.desktop.send(conversation.id, prompt, model);
      if (promptRevision.current === submittedRevision) updatePrompt("");
      await refresh();
    } catch (failure) { setError((failure as Error).message); }
    finally { sendingId.current = null; setBusy(false); }
  }
  async function signIn() {
    setSigningIn(true); setError(null);
    try { await window.desktop.login(); await refresh(true); }
    catch (failure) { setError((failure as Error).message); }
    finally { setSigningIn(false); }
  }
  async function changeConversation(thread: Conversation, action: "archive" | "restore" | "delete") {
    setError(null);
    try {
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
  async function openFile(path: string) {
    if (!selectedId) return;
    const request = ++previewRequest.current;
    setPreviewPath(path); setPreview(null); setPreviewError(null);
    try { const file = await window.desktop.preview(selectedId, path); if (request === previewRequest.current) setPreview(file); }
    catch (failure) { if (request === previewRequest.current) setPreviewError((failure as Error).message); }
  }
  return <div className="app-layout">
    <aside className="sidebar">
      <div className="flex items-center gap-2 px-2 py-3"><BrandMark /><span className="text-[13px] font-semibold">Experiential</span></div>
      <ProjectList projects={state.projects} conversations={state.conversations} selectedId={selectedId} runningId={state.active?.conversationId}
        onOpen={() => openConversation(window.desktop.chooseWorkspace())} onCreate={newConversation} onSelect={selectConversation} onAction={changeConversation} />
      {!signingIn && (state.connected || state.account) &&
        <AccountUsagePanel key={state.account?.label} completedRuns={completedRuns}
          onOpen={() => void window.desktop.openCredits().catch(() => setError("Could not open the Credits page in your browser."))} />}
      <AccountMenu account={state.account} connected={state.connected} signingIn={signingIn} switchDisabled={checking || !!state.active || busy}
        conversations={state.conversations} onLogin={() => void signIn()} onCancel={() => void window.desktop.cancelLogin()}
        onRefresh={() => void refresh(true).catch((failure: Error) => setError(failure.message))} onAction={changeConversation} />
    </aside>
    <main className="flex min-w-0 flex-1 flex-col">
      <header className="flex h-14 shrink-0 items-center gap-3 border-b border-line px-7">
        <span className="shrink-0 text-[13px] text-muted">EXP Code</span>
        {selected && <><span aria-hidden="true" className="text-line-strong">/</span><span className="truncate text-[13px] font-semibold" title={selected.title}>{selected.title}</span></>}
        <button aria-label="Workspace files" title="Workspace files" aria-expanded={!!selected && filesOpen}
          aria-controls={selected && filesOpen ? "workspace-files" : undefined} className="icon-button ml-auto shrink-0" disabled={!selected}
          onClick={() => setFilesOpen((open) => !open)}>{filesOpen && selected ? <PanelRightClose size={18} /> : <PanelRightOpen size={18} />}</button>
      </header>
      {error && <div role="alert" className="mx-6 mt-4 flex items-start gap-3 rounded-xl border border-danger/20 p-3 text-sm text-danger"><span>{error}</span><button className="ml-auto" aria-label="Dismiss error" onClick={() => setError(null)}><X size={16} /></button></div>}
      {state.connected && state.problem && <p role="alert" className="mx-6 mt-4 text-sm text-muted">{state.problem}</p>}
      {!state.connected && !state.conversations.length ? <WelcomeScreen checking={checking} signingIn={signingIn} problem={state.problem} signIn={() => void signIn()} cancel={() => void window.desktop.cancelLogin()} retry={() => { setChecking(true); void refresh(true).catch((failure: Error) => setError(failure.message)); }} /> : <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          <div ref={scrolling} className="min-h-0 flex-1 overflow-y-auto px-7" onScroll={() => { const node = scrolling.current; if (node) follows.current = node.scrollHeight - node.scrollTop - node.clientHeight < 100; }}>
            <div className="mx-auto max-w-[760px] space-y-10 py-8">
              {!turns.length ? <div className="mx-auto max-w-[610px] pb-8 pt-[12vh]">
                <BrandMark className="mb-6 h-11 w-11" /><h1 className="text-[30px] font-medium tracking-[-0.035em]">What are we working on?</h1>
                <p className="mb-8 mt-3 text-[15px] leading-7 text-muted">{selected?.temporary ? "This chat has its own temporary folder. Save files you want to keep before your computer clears temporary storage." : selected ? "EXP Code works directly in this project folder on your computer." : "Send a message to start in a temporary folder, or add a project from the sidebar to work with its files."}</p>
                {selected && <ChatStarters starters={STARTERS} onPick={updatePrompt} />}
                {selected && <p className="mt-5 text-xs leading-5 text-muted">Local commands run with your user permissions. Commands can access files outside the working directory. Model requests use the remote Experiential gateway.</p>}
              </div> : turns.map((turn) => <TurnView key={turn.id} turn={turn} running={state.active?.runId === turn.id} answer={updatePrompt} />)}
              <div ref={bottom} />
            </div>
          </div>
          <div className="mx-auto w-full max-w-[816px] shrink-0 px-7 pb-5 pt-3">
            {!state.connected && <p className="mb-3 text-xs text-muted">{signingIn ? "Finish signing in in your browser." : state.problem ?? "Sign in to connect to your models."}</p>}
            {state.active && !running && <button className="mb-3 text-xs text-accent" onClick={() => setView((current) => ({ ...current, selectedId: current.state.active?.conversationId ?? current.selectedId }))}>A conversation is running. Open it to stop or follow its progress.</button>}
            <ChatComposer value={prompt} onChange={updatePrompt} onSubmit={() => void send()} running={running} onStop={() => void window.desktop.stop().catch((failure: Error) => setError(failure.message))} sendDisabled={!prompt.trim() || !state.connected || !model || !!state.active || busy || signingIn} placeholder={selected && !selected.temporary ? "Ask EXP Code to work in this folder..." : "Message EXP Code..."}
              tools={<ModelPicker models={state.models} value={model} onChange={setModel} disabled={!state.connected || signingIn || !!state.active || busy} />}
              status={busy ? "Starting..." : running ? "Working locally" : ""} />
            <p className="mt-2.5 text-center text-[10px] text-muted">Conversations are saved on this computer. Review changes before using them.</p>
          </div>
        </div>
        {selected && filesOpen && <aside id="workspace-files" aria-label="Workspace files" className="files-panel"><div className="mb-5 flex items-center gap-2 text-xs font-medium"><FolderOpen size={15} />Workspace files<span className="ml-auto text-muted">{files.length}</span></div>{files.length ? files.map((file) => <button className="file-item" key={file.path} title={file.path} onClick={() => void openFile(file.path)}><FileText size={14} className="shrink-0 text-muted" /><span className="truncate">{file.path}</span></button>) : <p className="text-xs leading-6 text-muted">Files appear here after the agent starts working.</p>}</aside>}
      </div>}
    </main>
    {previewPath && <dialog ref={previewDialog} aria-label={`Preview ${previewPath}`} className="preview-modal" onClose={() => { setPreviewPath(null); previewRequest.current += 1; }}>
      <header className="flex items-center gap-3 border-b border-line p-4"><span className="min-w-0 flex-1 truncate text-sm font-medium">{previewPath}</span><button className="button" onClick={() => { if (selectedId) void window.desktop.reveal(selectedId, previewPath).catch((failure: Error) => setPreviewError(failure.message)); }}>Show in folder</button><button aria-label="Close preview" className="icon-button" onClick={() => { setPreviewPath(null); previewRequest.current += 1; }}><X size={18} /></button></header>
      <div className="min-h-0 flex-1 overflow-auto p-5">{previewError ? <p role="alert" className="text-sm text-muted">{previewError}</p> : preview?.image ? <img className="mx-auto max-h-full max-w-full" src={preview.image} alt={preview.path} /> : preview?.text !== undefined ? <pre className="whitespace-pre-wrap break-words text-xs leading-6">{preview.text}</pre> : <p className="text-sm text-muted">Loading preview...</p>}</div>
    </dialog>}
  </div>;
}
