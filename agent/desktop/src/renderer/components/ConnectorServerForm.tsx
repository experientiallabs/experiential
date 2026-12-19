import { useId, useMemo, useState, type FormEvent } from "react";
import { ChevronRight, Plus, X } from "lucide-react";
import { Segmented, Select } from "../ui/index.js";
import type { LocalPreset } from "../../connector-directory.js";
import { parsePaste, pasteSummary, type PastedServer } from "../../connector-paste.js";
import { CALL_TIMEOUT, MAX_ENV, MAX_HEADERS, RESULT_LIMIT, type ConnectorTransport, type CustomServerSpec } from "../../connector-spec.js";
import type { ConnectorStatus } from "../../shared.js";

/** One header or variable row. `saved` rows hold a value the host keeps; their field starts blank. */
export interface SecretRow { key: number; name: string; value: string; saved?: boolean }
interface Draft {
  name: string;
  transport: ConnectorTransport;
  url: string;
  command: string;
  args: string;
  headers: SecretRow[];
  env: SecretRow[];
  timeoutMinutes: string;
  resultLimit: string;
  clientId: string;
  clientSecret: string;
  scopes: string;
  redirectUrl: string;
}
let nextKey = 1;
const row = (name = "", value = "", saved = false): SecretRow => ({ key: nextKey++, name, value, ...(saved ? { saved } : {}) });
const empty = (): Draft => ({ name: "", transport: "stdio", url: "", command: "", args: "", headers: [], env: [], timeoutMinutes: "", resultLimit: "", clientId: "", clientSecret: "", scopes: "", redirectUrl: "" });
const fromSpec = (spec: CustomServerSpec): Draft => ({
  ...empty(), name: spec.name, transport: spec.transport, url: spec.url ?? "", command: spec.command ?? "", args: (spec.args ?? []).join("\n"),
  headers: Object.entries(spec.headers ?? {}).map(([name, value]) => row(name, value)), env: Object.entries(spec.env ?? {}).map(([name, value]) => row(name, value)),
  timeoutMinutes: spec.timeoutMs ? String(spec.timeoutMs / 60_000) : "", resultLimit: spec.resultLimit !== undefined ? String(spec.resultLimit) : "",
});
function fromStatus(status: ConnectorStatus): Draft {
  const server = status.server!;
  return { ...empty(), name: status.name, transport: server.transport, url: server.url ?? "", command: server.command ?? "", args: (server.args ?? []).join("\n"),
    headers: server.headerNames.map(name => row(name, "", true)), env: server.envNames.map(name => row(name, "", true)),
    timeoutMinutes: server.timeoutMs !== CALL_TIMEOUT.default ? String(server.timeoutMs / 60_000) : "", resultLimit: server.resultLimit !== RESULT_LIMIT.default ? String(server.resultLimit) : "",
    clientId: server.oauthClient?.clientId ?? "", scopes: server.oauthClient?.scopes ?? "", redirectUrl: server.oauthClient?.redirectUrl ?? "" };
}

/** The spec a draft describes. New blank rows are dropped; saved rows left blank keep their value. */
function toSpec(draft: Draft, editing: boolean): CustomServerSpec {
  const pairs = (rows: SecretRow[]) => {
    const kept = rows.filter(entry => entry.name.trim() && (entry.value !== "" || (editing && entry.saved)));
    return kept.length ? Object.fromEntries(kept.map(entry => [entry.name.trim(), entry.value])) : undefined;
  };
  const minutes = draft.timeoutMinutes.trim();
  const limit = draft.resultLimit.trim().replace(/[,\s]/g, "");
  const limits = { ...(minutes ? { timeoutMs: Math.round(Number(minutes) * 60_000) } : {}), ...(limit ? { resultLimit: Number(limit) } : {}) };
  if (draft.transport === "stdio") {
    const env = pairs(draft.env);
    return { name: draft.name, transport: "stdio", command: draft.command, args: draft.args.split("\n").map(arg => arg.trim()).filter(Boolean), ...(env ? { env } : {}), ...limits };
  }
  const headers = pairs(draft.headers);
  return { name: draft.name, transport: draft.transport, url: draft.url.trim(), ...(headers ? { headers } : {}), ...limits };
}

/** Name and value rows for headers or variables. Values are write-only: a saved one shows as saved. */
export function SecretRows({ label, rows, max, nameLabel, onChange, hint }: { label: string; rows: SecretRow[]; max: number; nameLabel: string; hint?: string; onChange: (rows: SecretRow[]) => void }) {
  const set = (key: number, patch: Partial<SecretRow>) => onChange(rows.map(entry => entry.key === key ? { ...entry, ...patch } : entry));
  return <fieldset className="server-rows">
    <legend>{label}</legend>
    {hint && <p className="server-hint">{hint}</p>}
    {rows.map(entry => <div className="server-row" key={entry.key}>
      <input aria-label={`${nameLabel} name`} placeholder="Name" value={entry.name} readOnly={entry.saved} autoComplete="off" spellCheck={false}
        onChange={event => set(entry.key, { name: event.target.value })} />
      <input aria-label={`Value of ${entry.name || "this " + nameLabel.toLowerCase()}`} type="password" placeholder={entry.saved ? "Saved. Leave blank to keep it" : "Value"} value={entry.value} autoComplete="off"
        onChange={event => set(entry.key, { value: event.target.value })} />
      <button type="button" className="icon-button" aria-label={`Remove ${entry.name || nameLabel.toLowerCase()}`} onClick={() => onChange(rows.filter(item => item.key !== entry.key))}><X size={14} /></button>
    </div>)}
    {rows.length < max && <button type="button" className="server-add-row" onClick={() => onChange([...rows, row()])}><Plus size={13} aria-hidden />{rows.length ? "Add another" : `Add ${nameLabel.toLowerCase()}`}</button>}
  </fieldset>;
}

/**
 * Adds or edits a custom MCP server. The paste box reads what setup guides give (a link, a command,
 * an mcpServers block); "Edit details" shows every field. A new server is tested and turns on once
 * it answers; a failed test leaves it saved but off with the reason.
 */
export function ConnectorServerForm({ editing, preset, signedIn, close }: { editing?: ConnectorStatus; preset?: LocalPreset; signedIn: boolean; close: () => void }) {
  const [draft, setDraft] = useState<Draft>(() => editing ? fromStatus(editing)
    : preset ? { ...empty(), name: preset.name, command: preset.command, args: preset.args.join("\n"), env: preset.env.map(name => row(name)) } : empty());
  const [paste, setPaste] = useState("");
  const [details, setDetails] = useState(Boolean(editing || preset));
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState("");
  const id = useId();
  const parsed = useMemo(() => paste.trim() ? parsePaste(paste) : null, [paste]);
  const many: PastedServer[] = parsed && "servers" in parsed && parsed.servers.length > 1 ? parsed.servers : [];
  const update = (patch: Partial<Draft>) => setDraft(current => ({ ...current, ...patch }));

  function pasted(text: string) {
    setPaste(text);
    const result = text.trim() ? parsePaste(text) : null;
    if (result && "servers" in result && result.servers.length === 1) {
      const [server] = result.servers;
      setDraft(current => ({ ...fromSpec(server!.spec), clientId: current.clientId, clientSecret: current.clientSecret, scopes: current.scopes, redirectUrl: current.redirectUrl }));
      if (server!.missing.length) setDetails(true);
    }
  }
  async function submit(event: FormEvent) {
    event.preventDefault();
    setWorking(true); setProblem("");
    try {
      if (many.length) {
        for (const server of many) await window.desktop.addCustomServer(server.spec, { enabled: true, test: true });
      } else {
        const spec = toSpec(draft, Boolean(editing));
        const oauthClient = draft.clientId.trim() ? { clientId: draft.clientId.trim(), scopes: draft.scopes.trim() || undefined, redirectUrl: draft.redirectUrl.trim() || undefined } : null;
        const secret = draft.clientSecret ? { clientSecret: draft.clientSecret } : {};
        if (editing) await window.desktop.updateCustomServer(editing.id, spec, { oauthClient, ...secret });
        else if (oauthClient) {
          // A sign-in app is part of the server's settings: save it off, then the update tests it with the app.
          const saved = await window.desktop.addCustomServer(spec, { enabled: false });
          await window.desktop.updateCustomServer(saved.id, spec, { oauthClient, ...secret });
        } else await window.desktop.addCustomServer(spec, { enabled: true, test: true, ...(preset ? { preset: preset.id } : {}) });
      }
      close();
    } catch (error) { setProblem((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); }
    finally { setWorking(false); }
  }
  const missing = parsed && "servers" in parsed && parsed.servers.length === 1 ? parsed.servers[0]!.missing : [];
  const title = editing ? `Edit ${editing.name}` : preset ? `Add ${preset.name}` : "Add an MCP server";
  const ready = many.length > 0 || (draft.name.trim() && (draft.transport === "stdio" ? draft.command.trim() : draft.url.trim()));
  return <form className="custom-connector server-form" aria-labelledby={id + "-title"} onSubmit={event => void submit(event)}>
    <div className="custom-connector-heading">
      <h4 id={id + "-title"}>{title}</h4>
      <button type="button" className="icon-button" aria-label="Close the server form" onClick={close}><X size={15} /></button>
    </div>
    <p>Commands run on this computer with the variables you give them; URL servers get the headers you give them. Only add software and addresses you trust.</p>
    {!editing && !preset && <label className="server-field">Paste the server's link or the setup command you were given
      <textarea rows={3} value={paste} onChange={event => pasted(event.target.value)} spellCheck={false} autoFocus placeholder="https://mcp.example.com/mcp, npx -y some-mcp, or an mcpServers block" />
    </label>}
    {parsed && ("error" in parsed ? <p role="alert" className="connector-problem">{parsed.error}</p>
      : <p className="server-ready" role="status">{pasteSummary(parsed.servers)}{missing.length ? `. Fill in ${missing.join(", ")} below.` : ""}</p>)}
    {!many.length && !details && <button type="button" className="server-details-toggle" onClick={() => setDetails(true)}>Edit details</button>}
    {!many.length && details && <div className="server-details">
      <label className="server-field">Name<input required maxLength={60} value={draft.name} onChange={event => update({ name: event.target.value })} autoComplete="off" autoFocus={Boolean(preset) || Boolean(editing)} /></label>
      <Segmented label="Connection type" className="server-choice" value={draft.transport === "stdio" ? "stdio" : "http"} onChange={(value) => update({ transport: value })}
        options={[{ value: "stdio", label: "Run a command", disabled: Boolean(editing) }, { value: "http", label: "Connect to a URL", disabled: Boolean(editing) }]} />
      {draft.transport === "stdio" ? <>
        <label className="server-field">Command<input required value={draft.command} onChange={event => update({ command: event.target.value })} placeholder="npx" autoComplete="off" spellCheck={false} /></label>
        <label className="server-field">Arguments, one per line<textarea rows={3} value={draft.args} onChange={event => update({ args: event.target.value })} spellCheck={false} /></label>
        <SecretRows label="Environment variables" nameLabel="Variable" rows={draft.env} max={MAX_ENV} onChange={env => update({ env })} />
      </> : <>
        <label className="server-field">Server URL<input required type="url" value={draft.url} onChange={event => update({ url: event.target.value })} placeholder="https://mcp.example.com/mcp" autoComplete="off" spellCheck={false} /></label>
        <div className="server-field"><span id={id + "-connection"}>Connection</span>
          <Select<ConnectorTransport> label="Connection" value={draft.transport} onChange={(transport) => update({ transport })}
            options={[{ value: "http", label: "Streamable HTTP (most servers)" }, { value: "sse", label: "SSE (older servers)" }]} />
        </div>
        <SecretRows label="Headers" nameLabel="Header" rows={draft.headers} max={MAX_HEADERS} hint="For example Authorization, with Bearer and your key." onChange={headers => update({ headers })} />
      </>}
      <details className="server-advanced">
        <summary><ChevronRight size={14} aria-hidden className="server-advanced-chevron" />Limits{draft.transport !== "stdio" ? " and sign-in app" : ""}</summary>
        <div className="server-advanced-grid">
          <label className="server-field">Call time limit, minutes<input inputMode="numeric" value={draft.timeoutMinutes} onChange={event => update({ timeoutMinutes: event.target.value })} placeholder="1" /></label>
          <label className="server-field">Result size limit, characters<input inputMode="numeric" value={draft.resultLimit} onChange={event => update({ resultLimit: event.target.value })} placeholder={RESULT_LIMIT.default.toLocaleString("en-US")} /></label>
          {draft.transport !== "stdio" && <>
            <label className="server-field">Sign-in app client ID<input value={draft.clientId} onChange={event => update({ clientId: event.target.value })} autoComplete="off" spellCheck={false} placeholder="Optional" /></label>
            <label className="server-field">Client secret<input type="password" value={draft.clientSecret} onChange={event => update({ clientSecret: event.target.value })} autoComplete="off" placeholder={editing?.server?.oauthClient?.secretSaved ? "Saved. Leave blank to keep it" : "Optional"} /></label>
            <label className="server-field">Scopes, separated by spaces<input value={draft.scopes} onChange={event => update({ scopes: event.target.value })} autoComplete="off" spellCheck={false} /></label>
            <label className="server-field">Redirect URI<input value={draft.redirectUrl} onChange={event => update({ redirectUrl: event.target.value })} autoComplete="off" spellCheck={false} placeholder="http://127.0.0.1:33418/callback" /></label>
          </>}
        </div>
        <p className="server-hint">A tool that runs past the time limit is stopped, and the bot is told it may not have finished. Longer results are saved to a file the bot can read.</p>
      </details>
    </div>}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <div className="custom-connector-actions">
      <button type="button" className="button" onClick={close}>Cancel</button>
      <button type="submit" className="button primary" disabled={!signedIn || working || !ready}>{working ? "Testing..." : editing ? "Save and test" : many.length ? `Add ${many.length} servers` : "Add"}</button>
    </div>
  </form>;
}
