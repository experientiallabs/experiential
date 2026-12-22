import { useEffect, useState, type FormEvent } from "react";
import type { LoginInfo } from "../../../../main/crew-features/shell/index.js";
import { Button, Checkbox, EmptyState, SettingsRow, SettingsSection as SettingsGroup } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { formatTime, problemOf, shell } from "./api.js";
import { LoginBots, vaultMatches } from "./settings-vault.js";

/** Example addresses in the empty fields (not words, so the same in every language). */
const EXAMPLE_SITE = "https://app.example.com/login";
const EXAMPLE_HOST = "accounts.example.net";

/** A host error: the vault's own errors are locale keys; anything else is shown as it came. */
export function loginProblem(t: (key: string) => string, error: unknown): string {
  const message = problemOf(error);
  return message.startsWith("logins.error.") ? t(message) : message;
}

/** The fields of a login: a write-only password and 2FA key; on a change, empty keeps the saved one. */
export function LoginFields({ username, setUsername, password, setPassword, totp, setTotp, keep, autoFocus }: {
  username: string; setUsername: (value: string) => void; password: string; setPassword: (value: string) => void;
  totp: string; setTotp: (value: string) => void; keep: boolean; autoFocus?: boolean;
}) {
  const t = useT();
  return <>
    <label className="crew-field">{t("logins.username")}
      <input value={username} autoComplete="off" spellCheck={false} maxLength={320} autoFocus={autoFocus} placeholder={t("logins.usernameHint")} onChange={(event) => setUsername(event.target.value)} />
    </label>
    <label className="crew-field">{t("logins.password")}
      <input type="password" autoComplete="new-password" spellCheck={false} value={password} required={!keep} placeholder={keep ? t("logins.keepPassword") : ""} onChange={(event) => setPassword(event.target.value)} />
    </label>
    <label className="crew-field">{t("logins.totp")}
      <input type="password" autoComplete="off" spellCheck={false} value={totp} placeholder={keep ? t("logins.keepTotp") : t("logins.totpHint")} onChange={(event) => setTotp(event.target.value)} />
    </label>
  </>;
}

/** Add or change one login (S-067), with its address rule (S-069). */
function LoginForm({ view, editing, done }: { view: CrewView; editing: LoginInfo | null; done: () => void }) {
  const t = useT();
  const [site, setSite] = useState(editing?.site ?? "");
  const [username, setUsername] = useState(editing?.username ?? "");
  const [password, setPassword] = useState("");
  const [totp, setTotp] = useState("");
  const [exactHost, setExactHost] = useState(editing?.exactHost ?? false);
  const [also, setAlso] = useState(editing?.alsoHosts.join(", ") ?? "");
  const [bots, setBots] = useState<"all" | string[]>(editing?.bots ?? "all");
  const [problem, setProblem] = useState("");
  const [saving, setSaving] = useState(false);
  async function submit(event: FormEvent) {
    event.preventDefault();
    setSaving(true); setProblem("");
    try {
      await shell.saveLogin({ ...(editing ? { id: editing.id } : {}), site, username: username.trim() || null, ...(password ? { password } : {}),
        ...(totp.trim() ? { totpKey: totp } : {}), exactHost, alsoHosts: also.split(/[\s,]+/).filter(Boolean), bots });
      done();
    } catch (error) { setProblem(loginProblem(t, error)); }
    finally { setSaving(false); }
  }
  return <form className="crew-shell-form" aria-label={editing ? t("logins.changeTitle", { host: editing.host }) : t("logins.addTitle")} onSubmit={(event) => void submit(event)}>
    <label className="crew-field">{t("logins.site")}
      <input value={site} autoFocus={!editing} spellCheck={false} required maxLength={2000} placeholder={EXAMPLE_SITE} onChange={(event) => setSite(event.target.value)} />
    </label>
    <LoginFields username={username} setUsername={setUsername} password={password} setPassword={setPassword} totp={totp} setTotp={setTotp} keep={!!editing} />
    {editing?.hasTotp && <Button variant="ghost" className="crew-shell-start" onClick={() => void shell.removeLoginTotp(editing.id).then(done, (error) => setProblem(loginProblem(t, error)))}>{t("logins.removeTotp")}</Button>}
    <Checkbox label={t("logins.exactHost")} checked={exactHost} onChange={(event) => setExactHost(event.target.checked)} />
    <label className="crew-field">{t("logins.alsoHosts")}
      <input value={also} spellCheck={false} maxLength={600} placeholder={EXAMPLE_HOST} onChange={(event) => setAlso(event.target.value)} />
    </label>
    <LoginBots view={view} value={bots} onChange={setBots} />
    <p className="crew-field-hint text-[12px]">{t("shell2.vault.limits")}</p>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <div className="crew-shell-form-actions">
      <Button type="submit" variant="primary" disabled={saving}>{t("logins.save")}</Button>
      <Button onClick={done}>{t("common.cancel")}</Button>
    </div>
  </form>;
}

/** Settings > Secrets > Logins: what bots can fill on a site's sign-in page with browser_fill_login. */
export function LoginsSettings({ view, query = "" }: { view: CrewView; query?: string }) {
  const t = useT();
  const [logins, setLogins] = useState<LoginInfo[] | null>(null);
  const [editing, setEditing] = useState<LoginInfo | "new" | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  const load = () => void shell.logins().then(setLogins, (error) => setProblem(loginProblem(t, error)));
  useEffect(load, []);
  const line = (login: LoginInfo) => [login.username ?? t("logins.noUsername"), t(login.source === "chat" ? "logins.fromChat" : "logins.addedHere"),
    login.hasTotp ? t("logins.hasTotp") : "", login.bots === "all" ? "" : login.bots.length === 0 ? t("shell2.vault.noBots")
      : login.bots.map((id) => view.roster.bots.find((bot) => bot.id === id)?.name).filter(Boolean).join(", "), login.usedAt ? t("logins.used", { when: formatTime(login.usedAt) }) : t("logins.unused")].filter(Boolean).join(" · ");
  const rule = (login: LoginInfo) => [login.exactHost ? t("logins.exactHostShort") : "", login.alsoHosts.length ? t("logins.alsoOn", { hosts: login.alsoHosts.join(", ") }) : ""].filter(Boolean).join(" · ");
  return <>
    <SettingsGroup>
      <SettingsRow title={t("logins.title")} description={t("logins.hint")}>
        <Button onClick={() => { setEditing("new"); setProblem(""); }}>{t("logins.add")}</Button>
      </SettingsRow>
    </SettingsGroup>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    {editing && <LoginForm view={view} editing={editing === "new" ? null : editing} done={() => { setEditing(null); load(); }} />}
    {logins && (logins.length === 0 ? !editing && <EmptyState>{t("logins.none")}</EmptyState>
      : <ul className="crew-shell-list" aria-label={t("logins.title")}>{logins.filter((login) => vaultMatches(query, login.host, login.username, login.site)).map((login) => <li key={login.id} className="crew-shell-secret">
        <div className="min-w-0 flex-1">
          <strong>{login.host}</strong>
          <p>{line(login)}</p>
          {rule(login) && <p>{rule(login)}</p>}
        </div>
        {deleting === login.id ? <>
          <Button variant="danger" onClick={() => void shell.removeLogin(login.id).then(() => { setDeleting(null); load(); }, (error) => setProblem(loginProblem(t, error)))}>{t("logins.deleteForGood")}</Button>
          <Button onClick={() => setDeleting(null)}>{t("common.cancel")}</Button>
        </> : <>
          <Button onClick={() => setEditing(login)}>{t("logins.change")}</Button>
          <Button className="settings-delete" onClick={() => setDeleting(login.id)}>{t("logins.delete")}</Button>
        </>}
      </li>)}</ul>)}
  </>;
}
