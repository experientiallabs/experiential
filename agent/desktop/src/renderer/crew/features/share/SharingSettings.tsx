import { useCallback, useEffect, useState } from "react";
import { Copy } from "lucide-react";
import type { ControlAccess, ControlInfo, ControlTokenView, ShareApi } from "../../../../main/crew-features/share.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { messageOf } from "./ShareDialog.js";
import { openShare } from "./store.js";

const api = crewFeature<ShareApi>("share");

function CopyBlock({ label, text }: { label: string; text: string }) {
  const [copied, setCopied] = useState(false);
  return <div className="share-code">
    <pre aria-label={label}>{text}</pre>
    <button className="icon-button" aria-label={`Copy ${label.toLowerCase()}`} title={copied ? "Copied" : "Copy"}
      onClick={() => void window.desktop.copyText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); })}><Copy size={14} /></button>
  </div>;
}

const date = (at: number | null) => at === null ? "never" : new Date(at).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
const origins: Record<string, string> = { paired: "allowed here", created: "made here", serve: "headless host", bot: "bot, this run" };

function KeyRow({ entry, onRevoke }: { entry: ControlTokenView; onRevoke(): void }) {
  return <div className="share-row items-center">
    <div className="share-row-copy">
      <strong>{entry.name}</strong>
      <span>{entry.scope === "read" ? "Read only" : "Read and control"}, {origins[entry.origin] ?? entry.origin}. Used {date(entry.lastUsedAt)}{entry.expiresAt !== null ? `, ends ${date(entry.expiresAt)}` : ""}.</span>
    </div>
    <button className="button" aria-label={`Revoke ${entry.name}`} onClick={onRevoke}>Revoke</button>
  </div>;
}

/** Keys of the control socket, bots allowed to use it, paused bots and channels. */
function ControlSection({ view, info }: { view: CrewView; info: ControlInfo | null }) {
  const [access, setAccess] = useState<ControlAccess | null>(null);
  const [name, setName] = useState("");
  const [scope, setScope] = useState<"read" | "control">("control");
  const [made, setMade] = useState<string | null>(null);
  const load = useCallback(() => { void api.access().then(setAccess, (error) => view.report(messageOf(error))); }, [view]);
  useEffect(load, [load, view.roster]);
  const act = (work: Promise<unknown>) => void work.then(load, (error) => view.report(messageOf(error)));
  const create = () => act(api.createKey(name.trim(), scope, 90).then(({ token }) => { setMade(token); setName(""); }));
  const login = info ? `exp-code crew login --data-dir ${JSON.stringify(info.dataDir)}` : "exp-code crew login";
  return <section className="flex flex-col gap-3" aria-label="Command line access">
    <h3 className="text-[13px] font-semibold">Command line access</h3>
    <p className="text-xs leading-5 text-muted">Each program asks here before it can reach Crew, and gets its own key.</p>
    <CopyBlock label="Sign in command" text={login} />
    {access && access.keys.length > 0 && <div className="share-list" aria-label="Keys">
      {access.keys.map((entry) => <KeyRow key={entry.id} entry={entry} onRevoke={() => act(api.revokeKey(entry.id))} />)}
    </div>}
    <form className="share-link" onSubmit={(event) => { event.preventDefault(); if (name.trim()) create(); }}>
      <input aria-label="Key name" placeholder="Name a key for a script" value={name} maxLength={80} onChange={(event) => setName(event.target.value)} />
      <select aria-label="Key scope" className="flex-none rounded-[6px] border border-line-strong bg-surface px-2 text-[13px] text-ink" value={scope} onChange={(event) => setScope(event.target.value as "read" | "control")}>
        <option value="control">Read and control</option>
        <option value="read">Read only</option>
      </select>
      <button className="button" type="submit" disabled={!name.trim()}>New key</button>
    </form>
    {made && <div className="flex flex-col gap-2" role="status">
      <span className="text-xs font-medium">Copy this key now. It is not shown again.</span>
      <CopyBlock label="New key" text={made} />
      <div><button className="button" onClick={() => setMade(null)}>Done</button></div>
    </div>}
    {access && access.bots.length > 0 && <div className="flex flex-col gap-1">
      <span className="text-xs font-medium">Bots that may use the command line (asked each run)</span>
      <div className="share-list">{access.bots.map((bot) => <div className="share-row items-center" key={bot.id}>
        <div className="share-row-copy"><strong>{bot.name}</strong></div>
        <button className="button" aria-label={`Stop ${bot.name} using the command line`} onClick={() => act(api.setBotControl(bot.id, false))}>Remove</button>
      </div>)}</div>
    </div>}
    {access && access.paused.length > 0 && <div className="flex flex-col gap-1">
      <span className="text-xs font-medium">Paused</span>
      <div className="share-list">{access.paused.map((entry) => <div className="share-row items-center" key={entry.id}>
        <div className="share-row-copy"><strong>{entry.kind === "channel" ? `#${entry.name}` : entry.name}</strong><span>Paused {date(entry.at)}. Nothing new starts.</span></div>
        <button className="button" aria-label={`Resume ${entry.name}`} onClick={() => act(api.setPaused({ kind: entry.kind, id: entry.id }, false))}>Resume</button>
      </div>)}</div>
    </div>}
  </section>;
}

/** Settings → Sharing: import, templates, export everything, and how scripts and MCP clients reach Crew. */
export function SharingSettings({ view }: { view: CrewView }) {
  const [info, setInfo] = useState<ControlInfo | null>(null);
  useEffect(() => { void api.control().then(setInfo, (error) => view.report(messageOf(error))); }, []);
  // The sharing dialog opens over Settings; closing it returns here.
  const go = openShare;
  return <div className="flex flex-col gap-6">
    <section className="flex flex-col gap-3" aria-label="Teams">
      <h3 className="text-[13px] font-semibold">Teams</h3>
      <div className="flex flex-wrap gap-2">
        <button className="button" onClick={() => go({ kind: "import" })}>Import…</button>
        <button className="button" onClick={() => go({ kind: "gallery" })}>Templates</button>
        <button className="button" disabled={!view.roster.bots.length} onClick={() => go({ kind: "export", target: { kind: "team" } })}>Export everything…</button>
      </div>
    </section>
    <section className="flex flex-col gap-3" aria-label="Scripts and other apps">
      <h3 className="text-[13px] font-semibold">Scripts and other apps</h3>
      <p className="text-xs leading-5 text-muted">{info?.running ? "The exp-code command line and MCP clients on this computer can list bots, send messages and wait for replies." : "Not available: Crew could not open its local control socket."}</p>
      {info && <>
        <span className="text-xs font-medium">MCP client configuration</span>
        <CopyBlock label="MCP configuration" text={info.mcpConfig} />
      </>}
    </section>
    {info?.running && <ControlSection view={view} info={info} />}
  </div>;
}
