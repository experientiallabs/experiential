import { useCallback, useEffect, useRef, useState } from "react";
import { FileText, FolderOpen, History, LogIn, PanelRightClose, PanelRightOpen, Plus, RefreshCw, X } from "lucide-react";
import type { Conversation, DesktopState, FilePreview, PlatformAccount, Turn } from "../shared.js";
import { mergeTurns } from "./events.js";
import { ChatComposer } from "./components/ChatComposer.js";
import { ChatStarters } from "./components/ChatStarters.js";
import { TurnView } from "./components/TurnView.js";
import { BrandMark } from "./components/BrandMark.js";
import { WelcomeScreen } from "./components/WelcomeScreen.js";

const STARTERS = ["Explain how this project is organized", "Find and fix a failing test", "Review recent changes for bugs", "Help me build something new"];
const empty: DesktopState = { conversations: [], active: null, connected: false, models: [], problem: null };

export function App({ account }: { account: PlatformAccount | null }) {
  const [state, setState] = useState(empty);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [cache, setCache] = useState<Record<string, Turn[]>>({});
  const [prompt, setPrompt] = useState("");
  const [model, setModel] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [signingIn, setSigningIn] = useState(false);
  const [checking, setChecking] = useState(true);
  const [filesOpen, setFilesOpen] = useState(true);
  const [preview, setPreview] = useState<FilePreview | null>(null);
  const [previewPath, setPreviewPath] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const scrolling = useRef<HTMLDivElement>(null);
  const follows = useRef(true);
  const promptRevision = useRef(0);
  const previewRequest = useRef(0);
  const refreshRequest = useRef(0);
  const historyMenu = useRef<HTMLDetailsElement>(null);
  const previewDialog = useRef<HTMLDialogElement>(null);
  const selected = state.conversations.find((item) => item.id === selectedId);
  const turns = selectedId ? cache[selectedId] ?? [] : [];
  const running = state.active?.conversationId === selectedId;
  const latestFiles = turns.flatMap((turn) => turn.events).findLast((event) => event.type === "files");
  const files = latestFiles?.files ?? [];

  const refresh = useCallback(async (refreshConnection = false) => {
    const request = ++refreshRequest.current;
    try {
      const next = await window.desktop.state(refreshConnection);
      if (request !== refreshRequest.current) return;
      setState(next);
      setSelectedId((id) => id ?? next.conversations[0]?.id ?? null);
      setModel((id) => next.models.some((entry) => entry.id === id) ? id : next.models.find((entry) => entry.id === "experiential-large-model")?.id ?? next.models[0]?.id ?? "");
    } catch (failure) {
      if (request === refreshRequest.current) throw failure;
    } finally { if (request === refreshRequest.current) setChecking(false); }
  }, []);
  useEffect(() => {
    const unsubscribe = window.desktop.onEvent((event) => {
      if (event.type === "events") setCache((current) => ({ ...current, [event.conversationId]: mergeTurns(current[event.conversationId] ?? [], [{ id: event.runId, index: event.index, events: event.events }]) }));
      if (event.type === "state") {
        setState((current) => ({ ...current, active: event.active }));
        if (!event.active) void refresh().catch((failure: Error) => setError(failure.message));
      }
      if (event.type === "error") setError(event.message);
    });
    void refresh().catch((failure: Error) => setError(failure.message));
    return () => { refreshRequest.current += 1; unsubscribe(); };
  }, [refresh]);
  useEffect(() => {
    setPreview(null); setPreviewPath(null); previewRequest.current += 1; follows.current = true;
    if (!selectedId) return;
    void window.desktop.history(selectedId).then((history) => setCache((current) => ({ ...current, [selectedId]: mergeTurns(current[selectedId] ?? [], history) }))).catch((failure: Error) => setError(failure.message));
  }, [selectedId]);
  useEffect(() => { if (follows.current) bottom.current?.scrollIntoView({ block: "end" }); }, [turns]);
  useEffect(() => { if (previewPath) previewDialog.current?.showModal(); }, [previewPath]);

  function updatePrompt(value: string) {
    promptRevision.current += 1;
    setPrompt(value);
  }
  async function chooseWorkspace() {
    setError(null);
    try {
      const conversation = await window.desktop.chooseWorkspace();
      if (conversation) {
        setState((current) => ({ ...current, conversations: [conversation, ...current.conversations] }));
        setSelectedId(conversation.id); updatePrompt("");
      }
    } catch (failure) { setError((failure as Error).message); }
  }
  async function send() {
    if (!selected || !prompt.trim() || !state.connected || !model || state.active || busy || signingIn) return;
    const submittedRevision = promptRevision.current;
    setBusy(true); setError(null); follows.current = true;
    try {
      await window.desktop.send(selected.id, prompt, model);
      if (promptRevision.current === submittedRevision) updatePrompt("");
      await refresh();
    } catch (failure) { setError((failure as Error).message); }
    finally { setBusy(false); }
  }
  async function signIn() {
    setSigningIn(true); setError(null);
    try { await window.desktop.login(account); await refresh(true); }
    catch (failure) { setError((failure as Error).message); }
    finally { setSigningIn(false); }
  }
  async function openFile(path: string) {
    if (!selectedId) return;
    const request = ++previewRequest.current;
    setPreviewPath(path); setPreview(null); setPreviewError(null);
    try { const file = await window.desktop.preview(selectedId, path); if (request === previewRequest.current) setPreview(file); }
    catch (failure) { if (request === previewRequest.current) setPreviewError((failure as Error).message); }
  }
  const folderName = (conversation: Conversation) => conversation.workspace.split(/[\\/]/).filter(Boolean).at(-1) ?? conversation.workspace;
  const connectLabel = !account ? "Sign in with Experiential" : account.organization ? `Connect Chat to ${account.organization.name}` : "Choose an organization";
  return <div className="app-layout">
    <main className="flex min-w-0 flex-1 flex-col">
      <header className="chat-header">
        <span className="shrink-0 text-[13px] font-medium">EXP Code</span>
        {selected && <span className="min-w-0 truncate text-xs text-muted" title={selected.workspace}>{folderName(selected)}</span>}
        <div className="ml-auto flex shrink-0 items-center gap-1">
          <span className="gateway-status"><i className={state.connected ? "bg-accent" : "bg-line-strong"} />{state.connected ? "Remote gateway connected" : "Not connected"}</span>
          <button aria-label="Refresh connection" title="Refresh connection" className="icon-button" onClick={() => void refresh(true).catch((failure: Error) => setError(failure.message))}><RefreshCw size={14} /></button>
          {!state.connected && !!state.conversations.length && <button className="button" disabled={checking || signingIn || busy} onClick={() => void signIn()}><LogIn size={14} />{account ? "Connect Chat" : "Sign in"}</button>}
          <button aria-label="New conversation" title="New conversation" className="icon-button" disabled={!state.connected} onClick={() => void chooseWorkspace()}><Plus size={17} /></button>
          <details className="history-menu" ref={historyMenu} onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false; }} onKeyDown={(event) => {
            if (event.key === "Escape") { event.currentTarget.open = false; event.currentTarget.querySelector("summary")?.focus(); }
          }}>
            <summary className="icon-button" aria-label="Conversation history" title="Conversation history"><History size={16} /></summary>
            <nav aria-label="Conversations" className="history-list">
              {!state.conversations.length && <p className="px-2 py-3 text-xs text-muted">No local conversations yet.</p>}
              {state.conversations.map((conversation) => <button key={conversation.id} aria-current={conversation.id === selectedId ? "true" : undefined} className={`conversation-item ${conversation.id === selectedId ? "selected" : ""}`} onClick={() => {
                setSelectedId(conversation.id); updatePrompt(""); setError(null);
                if (historyMenu.current) { historyMenu.current.open = false; historyMenu.current.querySelector("summary")?.focus(); }
              }}>
                <span className="block truncate text-[13px]">{conversation.title}</span>
                <span className="mt-1 flex items-center gap-1.5 truncate text-[11px] text-muted"><FolderOpen size={11} />{folderName(conversation)}{state.active?.conversationId === conversation.id && <span className="ml-auto h-1.5 w-1.5 rounded-full bg-accent" />}</span>
              </button>)}
            </nav>
          </details>
          <button aria-label="Toggle files" title="Workspace files" aria-expanded={filesOpen} className="icon-button" disabled={!selected} onClick={() => setFilesOpen(!filesOpen)}>{filesOpen ? <PanelRightClose size={17} /> : <PanelRightOpen size={17} />}</button>
        </div>
      </header>
      {error && <div role="alert" className="mx-6 mt-4 flex items-start gap-3 rounded-xl border border-danger/20 p-3 text-sm text-danger"><span>{error}</span><button className="ml-auto" aria-label="Dismiss error" onClick={() => setError(null)}><X size={16} /></button></div>}
      {state.connected && state.problem && <p role="alert" className="mx-6 mt-4 text-sm text-muted">{state.problem}</p>}
      {!state.connected && !state.conversations.length ? <WelcomeScreen checking={checking} signingIn={signingIn} account={account} label={connectLabel} problem={state.problem} signIn={() => void signIn()} retry={() => { setChecking(true); void refresh(true).catch((failure: Error) => setError(failure.message)); }} /> : <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          <div ref={scrolling} className="min-h-0 flex-1 overflow-y-auto px-7" onScroll={() => { const node = scrolling.current; if (node) follows.current = node.scrollHeight - node.scrollTop - node.clientHeight < 100; }}>
            <div className="mx-auto max-w-[760px] space-y-10 py-8">
              {!turns.length ? <div className="mx-auto max-w-[610px] pb-8 pt-[12vh]">
                <BrandMark className="mb-6 h-11 w-11" /><h1 className="text-[30px] font-medium tracking-[-0.035em]">What are we working on?</h1>
                <p className="mb-8 mt-3 text-[15px] leading-7 text-muted">Read files, write code, and get things done.<br />EXP Code works directly in a folder on your computer.</p>
                {selected ? <ChatStarters starters={STARTERS} onPick={updatePrompt} /> : <button className="button primary" onClick={() => void chooseWorkspace()}><FolderOpen size={16} />Choose a folder</button>}
                {selected && <p className="mt-5 text-xs leading-5 text-muted">Local commands run with your user permissions. The selected folder is a working directory, not a sandbox. Model requests use the remote Experiential gateway.</p>}
              </div> : turns.map((turn) => <TurnView key={turn.id} turn={turn} running={state.active?.runId === turn.id} answer={updatePrompt} />)}
              <div ref={bottom} />
            </div>
          </div>
          <div className="mx-auto w-full max-w-[816px] shrink-0 px-7 pb-5 pt-3">
            {!state.connected && <p className="mb-3 text-xs text-muted">{signingIn ? "Connecting to Experiential..." : state.problem ?? connectLabel}</p>}
            {state.active && !running && <button className="mb-3 text-xs text-accent" onClick={() => setSelectedId(state.active!.conversationId)}>A conversation is running. Open it to stop or follow its progress.</button>}
            <ChatComposer value={prompt} onChange={updatePrompt} onSubmit={() => void send()} running={running} onStop={() => void window.desktop.stop().catch((failure: Error) => setError(failure.message))} sendDisabled={!selected || !prompt.trim() || !state.connected || !model || !!state.active || busy || signingIn} placeholder={selected ? "Ask EXP Code to work in this folder..." : "Choose a folder to get started"}
              tools={<select aria-label="Model" className="max-w-[240px] rounded-lg bg-transparent px-2 py-1.5 text-xs outline-none" value={model} onChange={(event) => setModel(event.target.value)} disabled={!!state.active || busy}>{!state.models.length && <option value="">No models available</option>}{state.models.map((entry) => <option key={entry.id} value={entry.id}>{entry.id}</option>)}</select>}
              status={busy ? "Starting..." : running ? "Working locally" : ""} />
            <p className="mt-2.5 text-center text-[10px] text-muted">Conversations are saved on this computer. Review changes before using them.</p>
          </div>
        </div>
        {selected && filesOpen && <aside aria-label="Workspace files" className="files-panel"><div className="mb-5 flex items-center gap-2 text-xs font-medium"><FolderOpen size={15} />Workspace files<span className="ml-auto text-muted">{files.length}</span></div>{files.length ? files.map((file) => <button className="file-item" key={file.path} title={file.path} onClick={() => void openFile(file.path)}><FileText size={14} className="shrink-0 text-muted" /><span className="truncate">{file.path}</span></button>) : <p className="text-xs leading-6 text-muted">Files appear here after the agent starts working.</p>}</aside>}
      </div>}
    </main>
    {previewPath && <dialog ref={previewDialog} aria-label={`Preview ${previewPath}`} className="preview-modal" onClose={() => { setPreviewPath(null); previewRequest.current += 1; }}>
      <header className="flex items-center gap-3 border-b border-line p-4"><span className="min-w-0 flex-1 truncate text-sm font-medium">{previewPath}</span><button className="button" onClick={() => { if (selectedId) void window.desktop.reveal(selectedId, previewPath).catch((failure: Error) => setPreviewError(failure.message)); }}>Show in folder</button><button aria-label="Close preview" className="icon-button" onClick={() => { setPreviewPath(null); previewRequest.current += 1; }}><X size={18} /></button></header>
      <div className="min-h-0 flex-1 overflow-auto p-5">{previewError ? <p role="alert" className="text-sm text-muted">{previewError}</p> : preview?.image ? <img className="mx-auto max-h-full max-w-full" src={preview.image} alt={preview.path} /> : preview?.text !== undefined ? <pre className="whitespace-pre-wrap break-words text-xs leading-6">{preview.text}</pre> : <p className="text-sm text-muted">Loading preview...</p>}</div>
    </dialog>}
  </div>;
}
