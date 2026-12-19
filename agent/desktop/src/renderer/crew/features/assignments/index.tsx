import { useCallback, useEffect, useState, type FormEvent, type ReactNode } from "react";
import { ChevronRight, KeyRound, Plug } from "lucide-react";
import type { AssignmentsApi, CredentialRequest } from "../../../../main/crew-features/assignments.js";
import type { ToolView } from "../../../events.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { promptRenderers } from "../../slots/prompts.js";
import { Button, Card } from "../../../ui/index.js";
import { answeredPrompt } from "./HandOffCard.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { useT } from "../../locales/use-locale.js";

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
const loadRequests = (id: string) => api.credentialRequests(id);

/** The secure card a bot's request_credential opens: the secret goes straight to the app, never to the bot. */
function CredentialCard({ tool, running, view }: { tool: ToolView; running: boolean; view: CrewView }) {
  const requests = useConversation<CredentialRequest[]>(view.conversationId, loadRequests, []);
  const credentialId = typeof tool.args.credential_id === "string" ? tool.args.credential_id : "";
  const request = tool.done ? undefined : requests.find((entry) => entry.credentialId === credentialId);
  const [secret, setSecret] = useState("");
  const [saving, setSaving] = useState(false);
  const t = useT();
  const label = typeof tool.args.label === "string" ? tool.args.label : credentialId;
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!request || !secret.trim()) return;
    setSaving(true);
    try { await api.submitCredential(request.requestId, secret); setSecret(""); }
    catch (error) { view.report(messageOf(error)); }
    finally { setSaving(false); }
  };
  return <Card className="assignment-card" aria-label={t("voice.assign.credential", { label })}>
    <div className="assignment-card-head"><KeyRound size={14} aria-hidden="true" /><strong>{label}</strong>
      <span className="ms-auto text-xs text-muted">{tool.done ? tool.error ? t("voice.assign.notSaved") : t("voice.assign.saved") : request ? t("voice.assign.needed") : running ? t("voice.assign.opening") : t("voice.assign.closed")}</span>
    </div>
    {request && <>
      <p className="text-xs text-muted">{request.botName}: {request.reason}</p>
      <form className="assignment-reply" onSubmit={(event) => void submit(event)}>
        <input type="password" autoComplete="off" spellCheck={false} aria-label={label} placeholder={request.placeholder || t("voice.assign.pasteSecret")} value={secret} disabled={saving} onChange={(event) => setSecret(event.target.value)} />
        <Button size="sm" variant="ghost" disabled={saving} onClick={() => void api.declineCredential(request.requestId).catch((error) => view.report(messageOf(error)))}>{t("voice.assign.decline")}</Button>
        <Button size="sm" variant="primary" type="submit" disabled={saving || !secret.trim()}>{t("voice.assign.saveSecurely")}</Button>
      </form>
      <p className="text-xs text-muted">{t("voice.assign.encrypted")}</p>
    </>}
    {tool.done && !tool.error && <p className="text-xs text-muted">{t("voice.assign.savedAs", { id: credentialId })}</p>}
    {tool.done && tool.error && tool.output && <details className="crew-handoff-details"><summary><ChevronRight size={12} aria-hidden="true" />{t("ui.details")}</summary><p>{tool.output}</p></details>}
  </Card>;
}

/** The review of a bot's change to its own skills. */

/** A bot listing or adding an MCP server; an added one is saved off until the user turns it on. */
function ServerCard({ tool }: { tool: ToolView }) {
  const t = useT();
  if (tool.args.action !== "add") {
    return <Card className="assignment-card" aria-label={t("voice.assign.servers")}><div className="assignment-card-head"><Plug size={14} aria-hidden="true" /><strong>{t("voice.assign.servers")}</strong><span className="ms-auto text-xs text-muted">{tool.done ? t("voice.assign.listed") : t("voice.assign.reading")}</span></div></Card>;
  }
  const name = String(tool.args.name ?? "");
  const where = String(tool.args.url ?? tool.args.command ?? "");
  return <Card className="assignment-card" aria-label={t("voice.assign.server", { name })}>
    <div className="assignment-card-head"><Plug size={14} aria-hidden="true" /><strong>{name}</strong><span className="truncate font-mono text-xs text-muted">{where}</span>
      <span className={`ms-auto shrink-0 text-xs ${tool.error ? "text-danger" : "text-muted"}`}>{tool.done ? tool.error ? t("voice.assign.notAdded") : t("voice.assign.addedOff") : t("voice.assign.waiting")}</span>
    </div>
    {tool.done && !tool.error && <p className="text-xs text-muted">{t("voice.assign.turnOn")}</p>}
    {tool.done && tool.error && tool.output && <details className="crew-handoff-details"><summary><ChevronRight size={12} aria-hidden="true" />{t("ui.details")}</summary><p>{tool.output}</p></details>}
  </Card>;
}

/** A person's answer to a teammate's question: one quiet line, never the routing text the lead reads. */
function AnsweredPrompt({ prompt, bubble }: { prompt: string; bubble: ReactNode }) {
  const t = useT();
  const answered = answeredPrompt(prompt);
  if (!answered) return <>{bubble}</>;
  return <p className="assignment-answered">{t("teams.handoff.youAnswered", { name: answered.name, answer: answered.answer })}</p>;
}

promptRenderers.register({ id: "assignments-answer", order: 5, render: ({ prompt, bubble }) => <AnsweredPrompt prompt={prompt} bubble={bubble} /> });
// Hand-offs (the subagent tool) are drawn by the one hand-off card in rooms/handoffs.tsx, which reads these records.
messageRenderers.register(toolRenderer({ id: "assignments-credential", tool: "request_credential", render: ({ tool, running, view }) => <CredentialCard tool={tool} running={running} view={view} /> }));
messageRenderers.register(toolRenderer({ id: "assignments-mcp", tool: "mcp_server", render: ({ tool }) => <ServerCard tool={tool} /> }));
