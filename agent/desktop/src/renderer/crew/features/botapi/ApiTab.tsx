import { useCallback, useEffect, useState } from "react";
import { Copy } from "lucide-react";
import type { BotApiApi, BotApiMinted, BotApiView } from "../../../../main/crew-features/botapi.js";
import type { CrewBot } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";

const api = crewFeature<BotApiApi>("botapi");
type Call = BotApiView["calls"][number];

const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error)).replace(/^Error invoking remote method '[^']+': (?:Error: )?/, "");

/** "just now", "5 min ago", "3 h ago", or the date. */
export function ago(at: number, now = Date.now()): string {
  const seconds = Math.max(0, Math.round((now - at) / 1000));
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86_400) return `${Math.floor(seconds / 3600)} h ago`;
  return new Date(at).toLocaleDateString();
}

const size = (bytes: number) => bytes < 1024 ? `${bytes} B` : `${Math.round(bytes / 1024)} KB`;

/** What one call-log line says: the outcome in words, never the message. */
export function callWords(call: Call): string {
  const changes: Record<string, string> = { on: "API turned on", off: "API turned off", "new-key": "New key made", "as-you-on": "Acts as you turned on", "as-you-off": "Acts as you turned off", retry: "Retried from the app" };
  if (call.change) return changes[call.change] ?? call.change;
  const words: Record<number, string> = { 200: "Replied", 202: "Working", 400: "Unreadable", 401: "Wrong key", 404: "Not found", 409: "Bot busy", 413: "Too large", 415: "Unreadable", 429: "Limited", 502: "Failed", 503: "Signed out" };
  return words[call.status] ?? `Failed (${call.status})`;
}

/** "3 calls, last 5 min ago". */
export function callsLine(view: Pick<BotApiView, "callCount" | "lastCalledAt">, now = Date.now()): string {
  if (!view.callCount || view.lastCalledAt === null) return "No calls yet";
  return `${view.callCount} ${view.callCount === 1 ? "call" : "calls"}, last ${ago(view.lastCalledAt, now)}`;
}

function Switch({ label, checked, disabled, change }: { label: string; checked: boolean; disabled: boolean; change: (on: boolean) => void }) {
  return <input type="checkbox" role="switch" aria-label={label} className="browser-access-switch flex-none" checked={checked} disabled={disabled} onChange={(event) => change(event.target.checked)} />;
}

/** The API tab of a bot's profile: the switch, the key once with its curl command, "acts as you", and the call log. */
export function ApiTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const [state, setState] = useState<BotApiView | null>(null);
  const [minted, setMinted] = useState<BotApiMinted | null>(null);
  const [busy, setBusy] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");
  const load = useCallback(() => void api.view(bot.id).then(setState, (failure) => setError(messageOf(failure))), [bot.id]);
  useEffect(() => { setMinted(null); setState(null); load(); }, [load]);
  useCrewFeatureEvent("botapi", "calls", load);

  async function change(action: () => Promise<BotApiView | BotApiMinted>) {
    setBusy(true); setError(""); setConfirming(false);
    try {
      const next = await action();
      setState(next);
      setMinted("key" in next ? next : null);
    } catch (failure) { setError(messageOf(failure)); }
    finally { setBusy(false); }
  }
  const copy = (text: string) => void window.desktop.copyText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); }, () => setError("Could not copy."));

  const on = state?.enabled === true;
  return <section aria-label="Bot API" className="flex flex-col gap-3">
    <div className="flex items-start gap-4">
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <h3 className="!mb-0">Bot API</h3>
        <span className="text-[13px]">Let apps on this computer message {bot.name}</span>
      </div>
      <Switch label="Let apps talk to this bot" checked={on} disabled={!state || busy} change={(next) => void change(() => api.setEnabled(bot.id, next))} />
    </div>
    {state?.problem && <p role="alert" className="text-xs text-[var(--color-danger)]">{state.problem}</p>}
    {on && <>
      {minted ? <div className="flex flex-col gap-2">
        <div className="share-code">
          <pre aria-label="Command with key" className="whitespace-pre-wrap break-all">{minted.curl}</pre>
          <button className="icon-button" aria-label="Copy command" title={copied ? "Copied" : "Copy"} onClick={() => copy(minted.curl)}><Copy size={14} /></button>
        </div>
        <p className="text-xs font-medium text-[var(--color-danger)]">Copy it now. The key is not shown again.</p>
      </div> : <p className="text-xs text-muted">The key was shown once when it was made. Make a new one if you lost it.</p>}
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
        <dt className="text-muted">Address</dt><dd className="min-w-0 truncate font-mono text-[11px]" title={state.url ?? ""}>{state.url ?? "Not listening"}</dd>
        <dt className="text-muted">Port</dt><dd>{state.port ?? "none"}, this computer only</dd>
      </dl>
      <div className="flex items-start gap-4 border-t border-[var(--color-line)] pt-3">
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="text-[13px]">Acts as you</span>
          <span className={`text-xs ${state.actsAsYou ? "text-[var(--color-danger)]" : "text-muted"}`}>{state.actsAsYou ? `Whoever has the key can use ${bot.name}'s tools as you.` : "Off: API messages get no tools and are marked as outside input."}</span>
        </div>
        <Switch label="Acts as you" checked={state.actsAsYou} disabled={busy} change={(next) => void change(() => api.setActsAsYou(bot.id, next))} />
      </div>
      <div className="flex flex-wrap items-center gap-2 border-t border-[var(--color-line)] pt-3">
        {confirming ? <>
          <span className="text-xs text-muted">Apps using the old key stop working.</span>
          <button className="button" disabled={busy} onClick={() => void change(() => api.newKey(bot.id))}>Replace key</button>
          <button className="button" onClick={() => setConfirming(false)}>Cancel</button>
        </> : <button className="button" disabled={busy} onClick={() => setConfirming(true)}>New key</button>}
      </div>
    </>}
    {state && state.calls.length > 0 && <CallLog state={state} busy={busy} retry={(message) => void change(() => api.retry(bot.id, message))} />}
    {error && <p role="alert" className="text-xs text-[var(--color-danger)]">{error}</p>}
    {view.activity({ kind: "bot", id: bot.id }).awaitingApproval && on && <p className="text-xs text-muted">{bot.name} waits for you in the chat. API callers see "needs approval" until you answer.</p>}
  </section>;
}

function CallLog({ state, busy, retry }: { state: BotApiView; busy: boolean; retry: (message: string) => void }) {
  return <div className="flex flex-col gap-1.5 border-t border-[var(--color-line)] pt-3">
    <span className="text-xs font-semibold text-muted" aria-label="Call count">{callsLine(state)}</span>
    <ul aria-label="Calls" className="flex flex-col">
      {state.calls.map((call) => <li key={call.id} className="flex min-h-8 items-center gap-2 text-xs">
        <span className={`min-w-0 flex-1 truncate ${call.change ? "text-muted" : ""}`} title={callWords(call)}>
          {callWords(call)}{call.repeats && call.repeats > 1 ? ` (${call.repeats})` : ""}{call.asYou ? ", as you" : ""}
        </span>
        {call.retry && call.message && <button className="flex-none rounded-[6px] px-1.5 py-0.5 font-medium text-[var(--color-accent)] hover:bg-[var(--color-hover)]" disabled={busy} onClick={() => retry(call.message!)}>Retry</button>}
        {!call.change && <span className="flex-none font-mono text-[11px] text-muted">{call.status}{call.bytes ? ` · ${size(call.bytes)}` : ""}</span>}
        <span className="w-16 flex-none text-right text-muted">{ago(call.at)}</span>
      </li>)}
    </ul>
  </div>;
}
