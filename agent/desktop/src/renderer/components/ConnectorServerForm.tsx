import { useId, useMemo, useState, type FormEvent } from "react";
import { ChevronRight, Plus, X } from "lucide-react";
import { Segmented, Select } from "../ui/index.js";
import type { LocalPreset } from "../../connector-directory.js";
import { parsePaste, pasteSummary, type PastedServer } from "../../connector-paste.js";
import { CALL_TIMEOUT, MAX_ENV, MAX_HEADERS, RESULT_LIMIT, type ConnectorTransport, type CustomServerSpec } from "../../connector-spec.js";
import type { ConnectorStatus } from "../../shared.js";
import { useT } from "../crew/locales/use-locale.js";
import { argsFromText, argsText } from "./server-args.js";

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
  ...empty(), name: spec.name, transport: spec.transport, url: spec.url ?? "", command: spec.command ?? "", args: argsText(spec.args ?? []),
  headers: Object.entries(spec.headers ?? {}).map(([name, value]) => row(name, value)), env: Object.entries(spec.env ?? {}).map(([name, value]) => row(name, value)),
  timeoutMinutes: spec.timeoutMs ? String(spec.timeoutMs / 60_000) : "", resultLimit: spec.resultLimit !== undefined ? String(spec.resultLimit) : "",
});
function fromStatus(status: ConnectorStatus): Draft {
  const server = status.server!;
  return { ...empty(), name: status.name, transport: server.transport, url: server.url ?? "", command: server.command ?? "", args: argsText(server.args ?? []),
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
    return { name: draft.name, transport: "stdio", command: draft.command, args: argsFromText(draft.args), ...(env ? { env } : {}), ...limits };
  }
  const headers = pairs(draft.headers);
  return { name: draft.name, transport: draft.transport, url: draft.url.trim(), ...(headers ? { headers } : {}), ...limits };
}

/** Name and value rows for headers or variables. Values are write-only: a saved one shows as saved. */
export function SecretRows({ label, rows, max, kind, onChange, hint }: { label: string; rows: SecretRow[]; max: number; kind: "env" | "header"; hint?: string; onChange: (rows: SecretRow[]) => void }) {
  const t = useT();
  const set = (key: number, patch: Partial<SecretRow>) => onChange(rows.map(entry => entry.key === key ? { ...entry, ...patch } : entry));
  return <fieldset className="server-rows">
    <legend>{label}</legend>
    {hint && <p className="server-hint">{hint}</p>}
    {rows.map(entry => <div className="server-row" key={entry.key}>
      <input aria-label={t(`classic.settings.form.${kind}.name`)} placeholder={t("classic.settings.common.name")} value={entry.name} readOnly={entry.saved} autoComplete="off" spellCheck={false}
        onChange={event => set(entry.key, { name: event.target.value })} />
      <input aria-label={entry.name ? t("classic.settings.form.valueOfNamed", { name: entry.name }) : t(`classic.settings.form.${kind}.valueOf`)} type="password" placeholder={entry.saved ? t("classic.settings.common.savedKeepBlank") : t("classic.settings.common.value")} value={entry.value} autoComplete="off"
        onChange={event => set(entry.key, { value: event.target.value })} />
      <button type="button" className="icon-button" aria-label={entry.name ? t("classic.settings.common.removeNamed", { name: entry.name }) : t(`classic.settings.form.${kind}.remove`)} onClick={() => onChange(rows.filter(item => item.key !== entry.key))}><X size={14} /></button>
    </div>)}
    {rows.length < max && <button type="button" className="server-add-row" onClick={() => onChange([...rows, row()])}><Plus size={13} aria-hidden />{rows.length ? t("classic.settings.form.addAnother") : t(`classic.settings.form.${kind}.add`)}</button>}
  </fieldset>;
}

/**
 * Adds or edits a custom MCP server. The paste box reads what setup guides give (a link, a command,
 * an mcpServers block); "Edit details" shows every field. A new server is tested and turns on once
 * it answers; a failed test leaves it saved but off with the reason.
 */
export function ConnectorServerForm({ editing, preset, signedIn, close }: { editing?: ConnectorStatus; preset?: LocalPreset; signedIn: boolean; close: () => void }) {
  const [draft, setDraft] = useState<Draft>(() => editing ? fromStatus(editing)
    : preset ? { ...empty(), name: preset.name, command: preset.command, args: argsText(preset.args), env: preset.env.map(name => row(name)) } : empty());
  const [paste, setPaste] = useState("");
  const [details, setDetails] = useState(Boolean(editing || preset));
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState("");
  const id = useId();
  const t = useT();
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
  const title = editing ? t("classic.settings.form.editNamed", { name: editing.name }) : preset ? t("classic.settings.form.addNamed", { name: preset.name }) : t("classic.settings.form.addServer");
  const ready = many.length > 0 || (draft.name.trim() && (draft.transport === "stdio" ? draft.command.trim() : draft.url.trim()));
  return <form className="custom-connector server-form" aria-labelledby={id + "-title"} onSubmit={event => void submit(event)}>
    <div className="custom-connector-heading">
      <h4 id={id + "-title"}>{title}</h4>
      <button type="button" className="icon-button" aria-label={t("classic.settings.form.close")} onClick={close}><X size={15} /></button>
    </div>
    <p>{t("classic.settings.form.trust")}</p>
    {!editing && !preset && <label className="server-field">{t("classic.settings.form.paste")}
      <textarea rows={3} value={paste} onChange={event => pasted(event.target.value)} spellCheck={false} autoFocus placeholder={t("classic.settings.form.pastePlaceholder")} />
    </label>}
    {parsed && ("error" in parsed ? <p role="alert" className="connector-problem">{parsed.error}</p>
      : <p className="server-ready" role="status">{missing.length ? t("classic.settings.form.fillIn", { summary: pasteSummary(parsed.servers), names: missing.join(", ") }) : pasteSummary(parsed.servers)}</p>)}
    {!many.length && !details && <button type="button" className="server-details-toggle" onClick={() => setDetails(true)}>{t("classic.settings.common.editDetails")}</button>}
    {!many.length && details && <div className="server-details">
      <label className="server-field">{t("classic.settings.common.name")}<input required maxLength={60} value={draft.name} onChange={event => update({ name: event.target.value })} autoComplete="off" autoFocus={Boolean(preset) || Boolean(editing)} /></label>
      <Segmented label={t("classic.settings.form.connectionType")} className="server-choice" value={draft.transport === "stdio" ? "stdio" : "http"} onChange={(value) => update({ transport: value })}
        options={[{ value: "stdio", label: t("classic.settings.form.runCommand"), disabled: Boolean(editing) }, { value: "http", label: t("classic.settings.form.connectUrl"), disabled: Boolean(editing) }]} />
      {draft.transport === "stdio" ? <>
        <label className="server-field">{t("classic.settings.form.command")}<input required value={draft.command} onChange={event => update({ command: event.target.value })} placeholder="npx" autoComplete="off" spellCheck={false} /></label>
        <label className="server-field">{t("classic.settings.form.args")}<textarea rows={3} value={draft.args} onChange={event => update({ args: event.target.value })} spellCheck={false} /></label>
        <SecretRows label={t("classic.settings.form.envVars")} kind="env" rows={draft.env} max={MAX_ENV} onChange={env => update({ env })} />
      </> : <>
        <label className="server-field">{t("classic.settings.form.serverUrl")}<input required type="url" value={draft.url} onChange={event => update({ url: event.target.value })} placeholder="https://mcp.example.com/mcp" autoComplete="off" spellCheck={false} /></label>
        <div className="server-field"><span id={id + "-connection"}>{t("classic.settings.form.connection")}</span>
          <Select<ConnectorTransport> label={t("classic.settings.form.connection")} value={draft.transport} onChange={(transport) => update({ transport })}
            options={[{ value: "http", label: t("classic.settings.form.http") }, { value: "sse", label: t("classic.settings.form.sse") }]} />
        </div>
        <SecretRows label={t("classic.settings.form.headers")} kind="header" rows={draft.headers} max={MAX_HEADERS} hint={t("classic.settings.form.headersHint")} onChange={headers => update({ headers })} />
      </>}
      <details className="server-advanced">
        <summary><ChevronRight size={14} aria-hidden className="server-advanced-chevron" />{draft.transport !== "stdio" ? t("classic.settings.form.limitsAndSignIn") : t("classic.settings.form.limits")}</summary>
        <div className="server-advanced-grid">
          <label className="server-field">{t("classic.settings.form.timeLimit")}<input inputMode="numeric" value={draft.timeoutMinutes} onChange={event => update({ timeoutMinutes: event.target.value })} placeholder="1" /></label>
          <label className="server-field">{t("classic.settings.form.resultLimit")}<input inputMode="numeric" value={draft.resultLimit} onChange={event => update({ resultLimit: event.target.value })} placeholder={RESULT_LIMIT.default.toLocaleString("en-US")} /></label>
          {draft.transport !== "stdio" && <>
            <label className="server-field">{t("classic.settings.form.clientId")}<input value={draft.clientId} onChange={event => update({ clientId: event.target.value })} autoComplete="off" spellCheck={false} placeholder={t("classic.settings.common.optional")} /></label>
            <label className="server-field">{t("classic.settings.form.clientSecret")}<input type="password" value={draft.clientSecret} onChange={event => update({ clientSecret: event.target.value })} autoComplete="off" placeholder={editing?.server?.oauthClient?.secretSaved ? t("classic.settings.common.savedKeepBlank") : t("classic.settings.common.optional")} /></label>
            <label className="server-field">{t("classic.settings.form.scopes")}<input value={draft.scopes} onChange={event => update({ scopes: event.target.value })} autoComplete="off" spellCheck={false} /></label>
            <label className="server-field">{t("classic.settings.form.redirect")}<input value={draft.redirectUrl} onChange={event => update({ redirectUrl: event.target.value })} autoComplete="off" spellCheck={false} placeholder="http://127.0.0.1:33418/callback" /></label>
          </>}
        </div>
        <p className="server-hint">{t("classic.settings.form.limitsHint")}</p>
      </details>
    </div>}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <div className="custom-connector-actions">
      <button type="button" className="button" onClick={close}>{t("classic.settings.common.cancel")}</button>
      <button type="submit" className="button primary" disabled={!signedIn || working || !ready}>{working ? t("classic.settings.common.testing") : editing ? t("classic.settings.common.saveAndTest") : many.length ? t("classic.settings.form.addCount", { count: many.length }) : t("classic.settings.common.add")}</button>
    </div>
  </form>;
}
