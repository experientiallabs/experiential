import { useEffect, useState } from "react";
import { ArrowLeft, Globe, MessageSquare } from "lucide-react";
import type { ShellState } from "../shared.js";
import { App } from "./App.js";
import { BrandMark } from "./components/BrandMark.js";

export function DesktopWindow() {
  const [shell, setShell] = useState<ShellState | null>(null);
  const [problem, setProblem] = useState("");
  const [changing, setChanging] = useState(false);
  useEffect(() => {
    let received = false;
    const unsubscribe = window.desktop.onEvent((event) => {
      if (event.type === "shell") { received = true; setShell(event.shell); }
    });
    void window.desktop.shell().then((value) => { if (!received) setShell(value); }).catch((e: Error) => setProblem(e.message));
    return () => { received = true; unsubscribe(); };
  }, []);
  const perform = (work: Promise<void>) => { setProblem(""); void work.catch((e: Error) => setProblem(e.message)); };
  async function endSession(switching: boolean) {
    setChanging(true);
    try {
      await window.desktop.navigate("chat");
      const warning = await window.desktop.logout();
      if (switching) await window.desktop.login(null);
      if (warning) setProblem(warning);
    } finally { setChanging(false); }
  }
  const account = shell?.account;
  const chat = shell?.destination === "chat";
  return <div className="desktop-window">
    <header className="desktop-bar">
      <span className="flex items-center gap-2 pr-3 font-semibold"><BrandMark className="h-5 w-5" />Experiential</span>
      <nav aria-label="Desktop destinations" className="flex items-center gap-1">
        <button aria-current={chat ? "page" : undefined} onClick={() => perform(window.desktop.navigate("chat"))}><MessageSquare size={15} />Chat</button>
        <button aria-current={shell?.destination === "platform" ? "page" : undefined} onClick={() => perform(window.desktop.navigate("platform"))}><Globe size={15} />Platform</button>
      </nav>
      {shell?.destination === "platform" && <div className="flex min-w-0 items-center gap-2 text-muted">
        <button className="icon-button" aria-label="Back on Platform" disabled={!shell.canGoBack} onClick={() => perform(window.desktop.back())}><ArrowLeft size={15} /></button>
        <span className="truncate" dir="ltr">{shell.platformHost}</span>
      </div>}
      {account && <div className="ml-auto flex min-w-0 items-center gap-3">
        <span className="truncate text-muted" title={account.email ?? undefined}>{account.organization?.name ?? account.email}</span>
        <button disabled={changing} onClick={() => perform(endSession(true))}>Switch account</button>
        <button disabled={changing} onClick={() => perform(endSession(false))}>Sign out</button>
      </div>}
    </header>
    {problem && <p role="alert" className="px-5 py-2 text-sm text-danger">{problem}</p>}
    {shell && <div className="min-h-0 flex-1" hidden={!chat}>
      <App key={JSON.stringify([account?.sessionId, account?.organization?.id])} account={account ?? null} />
    </div>}
    {shell?.destination === "platform" && shell.platformError && <main className="m-auto space-y-4">
      <p role="alert">{shell.platformError}</p>
      <button className="button" onClick={() => perform(window.desktop.retryPlatform())}>Retry platform</button>
    </main>}
  </div>;
}
