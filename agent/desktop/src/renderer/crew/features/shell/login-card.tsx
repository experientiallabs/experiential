import { useCallback, useEffect, useState } from "react";
import { KeyRound } from "lucide-react";
import type { LoginRequest } from "../../../../main/crew-features/shell/index.js";
import type { ToolView } from "../../../events.js";
import { useT } from "../../locales/use-locale.js";
import { useCrewFeatureEvent } from "../../view.js";
import { SHELL, shell } from "./api.js";
import { LoginFields, loginProblem } from "./settings-logins.js";

/** The waiting request behind a running request_login call in this chat, read again when the host says they changed. */
function useLoginRequest(conversationId: string | null, site: unknown, running: boolean): LoginRequest | null {
  const [requests, setRequests] = useState<LoginRequest[]>([]);
  const reload = useCallback(() => { if (conversationId) void shell.loginRequests(conversationId).then(setRequests, () => setRequests([])); }, [conversationId]);
  useEffect(reload, [reload, running]);
  useCrewFeatureEvent(SHELL, "login-requests", (payload) => { if ((payload as { conversationId?: unknown }).conversationId === conversationId) reload(); });
  const host = (() => { try { return typeof site === "string" ? new URL(/^[a-z]+:\/\//i.test(site) ? site : `https://${site}`).host : ""; } catch { return ""; } })();
  return running ? requests.find((request) => request.host === host) ?? null : null;
}

/**
 * S-073: a bot asks the person to save a website login. The card takes the username, password and
 * an optional 2FA key into the login vault; the chat and the bot never see the values.
 */
export function LoginRequestCard({ tool, running, conversationId, botName }: { tool: ToolView; running: boolean; conversationId: string | null; botName: string }) {
  const t = useT();
  const request = useLoginRequest(conversationId, tool.args.site, running && !tool.done);
  const [username, setUsername] = useState(typeof tool.args.username === "string" ? tool.args.username : "");
  const [password, setPassword] = useState("");
  const [totp, setTotp] = useState("");
  const [exactHost, setExactHost] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const host = request?.host ?? (typeof tool.args.site === "string" ? tool.args.site.replace(/^https?:\/\//, "").split("/")[0] ?? "" : "");
  const act = async (action: () => Promise<unknown>) => {
    setBusy(true); setProblem("");
    try { await action(); setPassword(""); setTotp(""); } catch (error) { setProblem(loginProblem(t, error)); } finally { setBusy(false); }
  };
  const settled = tool.done ? (tool.error ? t("logins.card.stopped") : tool.output.startsWith("Saved.") ? t("logins.card.saved", { host }) : t("logins.card.notSaved")) : null;
  return <section className="crew-card" aria-label={t("logins.card.label")}>
    <div className="crew-card-head"><KeyRound size={14} aria-hidden /><h2>{t("logins.card.title", { name: request?.botName ?? botName, host })}</h2></div>
    {typeof tool.args.why === "string" && tool.args.why && <p className="crew-card-body">{tool.args.why}</p>}
    {settled ? <p className="crew-card-meta" role="status">{settled}</p> : !request ? <p className="crew-card-meta">{t("logins.card.waiting")}</p> : <>
      <form className="mt-3 flex flex-col gap-3" aria-label={t("logins.card.form", { host })} onSubmit={(event) => { event.preventDefault(); void act(() => shell.answerLoginRequest(request.id, { username, password, totpKey: totp, exactHost })); }}>
        <LoginFields username={username} setUsername={setUsername} password={password} setPassword={setPassword} totp={totp} setTotp={setTotp} keep={false} autoFocus />
        <label className="crew-shell-check"><input type="checkbox" checked={exactHost} onChange={(event) => setExactHost(event.target.checked)} />{t("logins.exactHost")}</label>
        <p className="crew-card-meta">{t("logins.card.private", { name: request.botName })}</p>
        <div className="crew-card-actions">
          <span className="flex-1" />
          <button type="button" className="button" disabled={busy} onClick={() => void act(() => shell.declineLoginRequest(request.id))}>{t("logins.card.notNow")}</button>
          <button type="submit" className="button primary" disabled={busy || !password}>{t("logins.card.save")}</button>
        </div>
      </form>
    </>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}
