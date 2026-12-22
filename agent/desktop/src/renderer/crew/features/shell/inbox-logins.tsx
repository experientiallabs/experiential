import { useCallback, useEffect, useState } from "react";
import type { LoginRequest } from "../../../../main/crew-features/shell/index.js";
import { Button, Checkbox } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { useCrewFeatureEvent } from "../../view.js";
import { inboxSections } from "../../slots/inbox.js";
import { SHELL, shell } from "./api.js";
import { LoginFields, loginProblem } from "./settings-logins.js";

/** Every waiting login request, read again whenever one changes. */
function useLoginRequests(): LoginRequest[] {
  const [requests, setRequests] = useState<LoginRequest[]>([]);
  const reload = useCallback(() => void shell.allLoginRequests().then(setRequests, () => setRequests([])), []);
  useEffect(reload, [reload]);
  useCrewFeatureEvent(SHELL, "login-requests", reload);
  return requests;
}

/** One bot's login request, answered right here with the chat card's own fields. */
function LoginRequestRow({ request }: { request: LoginRequest }) {
  const t = useT();
  const [username, setUsername] = useState(request.username ?? "");
  const [password, setPassword] = useState("");
  const [totp, setTotp] = useState("");
  const [exactHost, setExactHost] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const act = async (action: () => Promise<unknown>) => {
    setBusy(true); setProblem("");
    try { await action(); } catch (error) { setProblem(loginProblem(t, error)); setBusy(false); }
  };
  return <li className="crew-inbox-login">
    <p className="crew-inbox-login-title">{t("logins.card.title", { name: request.botName, host: request.host })}</p>
    {request.reason && <p className="crew-card-meta">{request.reason}</p>}
    <form className="crew-shell-card-form" aria-label={t("logins.card.form", { host: request.host })}
      onSubmit={(event) => { event.preventDefault(); void act(() => shell.answerLoginRequest(request.id, { username, password, totpKey: totp, exactHost })); }}>
      <LoginFields username={username} setUsername={setUsername} password={password} setPassword={setPassword} totp={totp} setTotp={setTotp} keep={false} />
      <Checkbox label={t("logins.exactHost")} checked={exactHost} onChange={(event) => setExactHost(event.target.checked)} />
      <div className="crew-card-actions">
        <span className="flex-1" />
        <Button size="sm" variant="ghost" disabled={busy} onClick={() => void act(() => shell.declineLoginRequest(request.id))}>{t("logins.card.notNow")}</Button>
        <Button size="sm" type="submit" variant="primary" disabled={busy || !password}>{t("logins.card.save")}</Button>
      </div>
    </form>
    {problem && <p role="alert" className="crew-cap-problem">{problem}</p>}
  </li>;
}

/** The Inbox's Sign-ins: a bot asking for a website login is answered here too, not only on its chat's card. */
function InboxLogins() {
  const t = useT();
  const requests = useLoginRequests();
  if (!requests.length) return null;
  return <section className="crew-inbox-section" aria-label={t("roster.inbox.signIns")}>
    <h3 className="crew-inbox-label">{t("roster.inbox.signIns")}</h3>
    <ul className="crew-inbox-list">{requests.map((request) => <LoginRequestRow key={request.id} request={request} />)}</ul>
  </section>;
}

inboxSections.register({ id: "sign-ins", order: 5, waitsOnYou: true, render: () => <InboxLogins /> });
