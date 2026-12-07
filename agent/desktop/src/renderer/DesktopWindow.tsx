import { useEffect, useState } from "react";
import type { ShellState } from "../shared.js";
import { App } from "./App.js";

export function DesktopWindow() {
  const [shell, setShell] = useState<ShellState | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let received = false;
    const unsubscribe = window.desktop.onEvent((event) => {
      if (event.type === "shell") { received = true; setShell(event.shell); }
    });
    void window.desktop.shell().then((value) => { if (!received) setShell(value); }).catch((e: Error) => setError(e.message));
    return () => { received = true; unsubscribe(); };
  }, []);
  useEffect(() => {
    if (shell?.theme) document.documentElement.dataset.theme = shell.theme;
    else delete document.documentElement.dataset.theme;
  }, [shell?.theme]);
  const problem = error || shell?.platformError;
  const account = shell?.account ?? null;
  return <>
    {shell && <div className="h-full" hidden={!!problem}>
      <App key={JSON.stringify([account?.userId, account?.sessionId, account?.organization?.id])} account={account} />
    </div>}
    {problem && <main className="grid h-full place-content-center justify-items-start gap-4 px-8">
      <p role="alert">{problem}</p>
      <button className="button" onClick={() => { setError(""); void window.desktop.retryPlatform().catch((e: Error) => setError(e.message)); }}>Retry platform</button>
    </main>}
  </>;
}
