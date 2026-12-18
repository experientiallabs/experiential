import { useCallback, useEffect, useState, type FormEvent } from "react";
import { KeyRound, Plug, Sparkles } from "lucide-react";
import type { Assignment, AssignmentsApi, CredentialRequest } from "../../../../main/crew-features/assignments.js";
import type { ToolView } from "../../../events.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { HandOffCards, handOffItems } from "./HandOffCard.js";

const api = crewFeature<AssignmentsApi>("assignments");
const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error)).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** A conversation's data from the host, read again whenever the host says it changed. */
function useConversation<T>(conversationId: string | null, load: (id: string) => Promise<T>, empty: T): T {
  const [value, setValue] = useState<T>(empty);
  const reload = useCallback(() => {
    if (!conversationId) return;
    void load(conversationId).then(setValue, () => {});
  }, [conversationId, load]);
  useEffect(reload, [reload]);
  useCrewFeatureEvent("assignments", "changed", (payload) => {
    if ((payload as { conversationId?: unknown })?.conversationId === conversationId) reload();
  });
  return value;
}
const loadAssignments = (id: string) => api.list(id);
const loadRequests = (id: string) => api.credentialRequests(id);

function SubagentCards({ toolId, turn, running, view }: { toolId: string; turn: Parameters<typeof handOffItems>[0]; running: boolean; view: CrewView }) {
  const records = useConversation<Assignment[]>(view.conversationId, loadAssignments, []);
  return <HandOffCards items={handOffItems(turn, toolId, records, running)} bots={view.roster.bots} running={running} view={view} />;
}

/** The secure card a bot's request_credential opens: the secret goes straight to the app, never to the bot. */
function CredentialCard({ tool, running, view }: { tool: ToolView; running: boolean; view: CrewView }) {
  const requests = useConversation<CredentialRequest[]>(view.conversationId, loadRequests, []);
  const credentialId = typeof tool.args.credential_id === "string" ? tool.args.credential_id : "";
  const request = tool.done ? undefined : requests.find((entry) => entry.credentialId === credentialId);
  const [secret, setSecret] = useState("");
  const [saving, setSaving] = useState(false);
  const label = typeof tool.args.label === "string" ? tool.args.label : credentialId;
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!request || !secret.trim()) return;
    setSaving(true);
    try { await api.submitCredential(request.requestId, secret); setSecret(""); }
    catch (error) { view.report(messageOf(error)); }
    finally { setSaving(false); }
  };
  return <section className="assignment-card" aria-label={`Credential: ${label}`}>
    <div className="assignment-card-head"><KeyRound size={14} aria-hidden="true" /><strong>{label}</strong>
      <span className="ml-auto text-xs text-muted">{tool.done ? tool.error ? "not saved" : "saved" : request ? "needed" : running ? "opening" : "closed"}</span>
    </div>
    {request && <>
      <p className="text-xs text-muted">{request.botName}: {request.reason}</p>
      <form className="assignment-reply" onSubmit={(event) => void submit(event)}>
        <input type="password" autoComplete="off" spellCheck={false} aria-label={label} placeholder={request.placeholder || "Paste the secret"} value={secret} disabled={saving} onChange={(event) => setSecret(event.target.value)} />
        <button type="button" className="button" disabled={saving} onClick={() => void api.declineCredential(request.requestId).catch((error) => view.report(messageOf(error)))}>Decline</button>
        <button type="submit" className="button" disabled={saving || !secret.trim()}>Save securely</button>
      </form>
      <p className="text-[11px] text-muted">Encrypted on this computer. The bot gets a handle, never the secret.</p>
    </>}
    {tool.done && !tool.error && <p className="text-xs text-muted">Saved as credential:{credentialId}</p>}
    {tool.done && tool.error && <p className="text-xs text-danger">{tool.output}</p>}
  </section>;
}

/** The review of a bot's change to its own skills. */
function SkillCard({ tool }: { tool: ToolView }) {
  const action = String(tool.args.action ?? "");
  const name = String(tool.args.name ?? "");
  const verb = action === "add" ? "Add skill" : action === "update" ? "Update skill" : action === "remove" ? "Remove skill" : "Skill";
  const status = tool.done ? tool.error ? "not changed" : action === "remove" ? "removed" : action === "add" ? "added" : "updated" : "waiting for approval";
  return <section className="assignment-card" aria-label={`${verb} ${name}`}>
    <div className="assignment-card-head"><Sparkles size={14} aria-hidden="true" /><strong>{verb}</strong><span className="font-mono text-xs">{name}</span>
      <span className={`ml-auto text-xs ${tool.error ? "text-danger" : "text-muted"}`}>{status}</span>
    </div>
    {typeof tool.args.description === "string" && <p className="text-xs text-muted">{tool.args.description}</p>}
    {typeof tool.args.instructions === "string" && <details className="assignment-details"><summary className="text-xs">Instructions</summary><pre>{tool.args.instructions}</pre></details>}
    {tool.done && tool.error && <p className="text-xs text-danger">{tool.output}</p>}
  </section>;
}

/** A bot listing or adding an MCP server; an added one is saved off until the user turns it on. */
function ServerCard({ tool }: { tool: ToolView }) {
  if (tool.args.action !== "add") {
    return <section className="assignment-card" aria-label="MCP servers"><div className="assignment-card-head"><Plug size={14} aria-hidden="true" /><strong>MCP servers</strong><span className="ml-auto text-xs text-muted">{tool.done ? "listed" : "reading"}</span></div></section>;
  }
  const name = String(tool.args.name ?? "");
  const where = String(tool.args.url ?? tool.args.command ?? "");
  return <section className="assignment-card" aria-label={`MCP server ${name}`}>
    <div className="assignment-card-head"><Plug size={14} aria-hidden="true" /><strong>{name}</strong><span className="truncate font-mono text-xs text-muted">{where}</span>
      <span className={`ml-auto shrink-0 text-xs ${tool.error ? "text-danger" : "text-muted"}`}>{tool.done ? tool.error ? "not added" : "added, off" : "waiting for approval"}</span>
    </div>
    {tool.done && !tool.error && <p className="text-xs text-muted">Turn it on in Settings, Connectors.</p>}
    {tool.done && tool.error && <p className="text-xs text-danger">{tool.output}</p>}
  </section>;
}

messageRenderers.register(toolRenderer({ id: "assignments-subagent", tool: "subagent", render: ({ toolId, turn, running, view }) => <SubagentCards toolId={toolId} turn={turn} running={running} view={view} /> }));
messageRenderers.register(toolRenderer({ id: "assignments-credential", tool: "request_credential", render: ({ tool, running, view }) => <CredentialCard tool={tool} running={running} view={view} /> }));
messageRenderers.register(toolRenderer({ id: "assignments-skill", tool: "skill_manage", render: ({ tool }) => <SkillCard tool={tool} /> }));
messageRenderers.register(toolRenderer({ id: "assignments-mcp", tool: "mcp_server", render: ({ tool }) => <ServerCard tool={tool} /> }));
