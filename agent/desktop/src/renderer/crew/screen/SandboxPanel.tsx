import { useEffect, useState } from "react";
import { FolderOpen } from "lucide-react";
import type { SandboxStatus } from "../../../main/crew/computer/api.js";
import { computerApi } from "./state.js";

const stateWords = { missing: "Not created", stopped: "Stopped", running: "Running" } as const;

/** The bot's private Linux sandbox: whether a runtime is there, and its lifecycle. */
export function SandboxPanel({ botId, botName }: { botId: string; botName: string }) {
  const [status, setStatus] = useState<SandboxStatus | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let live = true;
    setStatus(null);
    void computerApi.sandbox(botId).then((value) => { if (live) setStatus(value); }, (error: Error) => { if (live) setProblem(error.message); });
    return () => { live = false; };
  }, [botId]);
  async function act(action: "create" | "start" | "stop" | "remove") {
    setBusy(action); setProblem("");
    try { setStatus(await computerApi.sandboxAction(botId, action)); } catch (error) { setProblem((error as Error).message); } finally { setBusy(null); }
  }
  if (!status) return <p className="screen-note">{problem || "Checking for a container runtime..."}</p>;
  if (!status.runtime) return <div className="screen-note">
    <p>A private sandbox runs in Docker Desktop or Podman on this Mac. Start one, then check again.</p>
    {problem && <p role="alert" className="text-danger">{problem}</p>}
  </div>;
  return <section aria-label="Sandbox" className="screen-sandbox">
    <div className="screen-kv"><span>State</span><strong>{busy === "create" ? "Creating..." : stateWords[status.state]}</strong></div>
    <div className="screen-kv"><span>Runtime</span><span>{status.runtime.name} {status.runtime.version}</span></div>
    <div className="screen-kv"><span>Image</span><span className="font-mono text-[11px]">{status.image}</span></div>
    <div className="screen-actions">
      {status.state === "missing" && <button type="button" className="button" disabled={busy !== null} onClick={() => void act("create")}>Create sandbox</button>}
      {status.state === "stopped" && <button type="button" className="button" disabled={busy !== null} onClick={() => void act("start")}>Start</button>}
      {status.state === "running" && <button type="button" className="button" disabled={busy !== null} onClick={() => void act("stop")}>Stop</button>}
      {status.state !== "missing" && <button type="button" className="button" data-danger disabled={busy !== null} aria-label={`Delete ${botName}'s sandbox`} onClick={() => void act("remove")}>Delete</button>}
      <button type="button" className="icon-button" aria-label="Open the sandbox folder" title="Open the sandbox folder" onClick={() => void computerApi.openSandboxFolder(botId).catch((error: Error) => setProblem(error.message))}><FolderOpen size={14} /></button>
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}
