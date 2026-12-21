import { useEffect, useState, type FormEvent } from "react";
import { Copy } from "lucide-react";
import { toolDisplayName } from "../../connector-writes.js";
import type { ConnectorStatus, ToolGrant } from "../../shared.js";
import { useT } from "../crew/locales/use-locale.js";

const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** Saved "Always allow" grants, of one connector or one conversation, kept current with the host. */
export function useToolGrants(filter: { provider?: string; conversationId?: string }) {
  const [grants, setGrants] = useState<ToolGrant[]>([]);
  const key = JSON.stringify(filter);
  useEffect(() => {
    let version = 0;
    const read = () => { const v = ++version; void window.desktop.toolGrants(JSON.parse(key) as typeof filter).then(result => { if (v === version) setGrants(result); }, () => {}); };
    read();
    const stop = window.desktop.onEvent(event => { if (event.type === "tool-review" || event.type === "connectors-changed") read(); });
    return () => { version++; stop(); };
  }, [key]);
  return grants;
}

/** The "Always allow" list with Remove. `by` names what each grant is for: the tool, or the bot too. */
export function ToolGrantList({ grants, owner }: { grants: ToolGrant[]; owner?: (grant: ToolGrant) => string }) {
  const [problem, setProblem] = useState("");
  const t = useT();
  if (!grants.length) return null;
  return <div className="grant-list">
    <h5>{t("classic.settings.accounts.alwaysAllowed")}</h5>
    <ul aria-label={t("classic.settings.accounts.alwaysAllowedTools")}>
      {grants.map(grant => <li key={grant.id}>
        <span className="grant-copy"><code title={grant.tool}>{toolDisplayName(grant.tool)}</code><span>{owner ? owner(grant) : grant.providerName}{grant.account ? ` · ${grant.account}` : ""}</span></span>
        <button type="button" className="link-button" aria-label={t("classic.settings.accounts.stopAllowing", { name: toolDisplayName(grant.tool) })}
          onClick={() => void window.desktop.removeToolGrant(grant.id).catch(error => setProblem(message(error)))}>{t("classic.settings.common.remove")}</button>
      </li>)}
    </ul>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </div>;
}

function CopyButton({ text, label }: { text: string; label: string }) {
  const [done, setDone] = useState(false);
  const t = useT();
  return <button type="button" className="icon-button" aria-label={label} title={done ? t("classic.settings.accounts.copied") : label}
    onClick={() => void window.desktop.copyText(text).then(() => { setDone(true); setTimeout(() => setDone(false), 1_500); })}><Copy size={13} /></button>;
}

/**
 * Every account of a connector: its label (copyable), signed-out state, and Disconnect or
 * Reconnect per account, plus Add account with a label unique for this connector.
 */
export function ConnectorAccounts({ row, signedIn, canAdd }: { row: ConnectorStatus; signedIn: boolean; canAdd: boolean }) {
  const [adding, setAdding] = useState(false);
  const [label, setLabel] = useState("");
  const [problem, setProblem] = useState("");
  const [working, setWorking] = useState(false);
  const accounts = row.accounts ?? [];
  const t = useT();
  async function act(action: () => Promise<void>) {
    setWorking(true); setProblem("");
    try { await action(); setAdding(false); setLabel(""); }
    catch (error) { setProblem(message(error)); }
    finally { setWorking(false); }
  }
  function add(event: FormEvent) {
    event.preventDefault();
    void act(() => window.desktop.addAccount(row.id, label.trim()));
  }
  if (!accounts.length) return null;
  return <div className="account-list">
    <ul aria-label={t("classic.settings.accounts.listNamed", { name: row.name })}>
      {accounts.map(account => <li key={account.connectionId} data-signed-out={account.signedOut ? "true" : undefined}>
        <span className="account-copy"><span className="account-label">{account.label}</span>
          {account.signedOut && <span className="account-state">{t("classic.settings.accounts.signedOut")}</span>}</span>
        <CopyButton text={account.label} label={t("classic.settings.accounts.copyNamed", { name: account.label })} />
        {account.signedOut
          ? <button type="button" className="link-button" disabled={!signedIn || working} onClick={() => void act(() => window.desktop.reconnectAccount(row.id, account.connectionId))}>{t("classic.settings.common.reconnect")}</button>
          : <button type="button" className="link-button" disabled={working} aria-label={t("classic.settings.accounts.disconnectFrom", { account: account.label, name: row.name })}
            onClick={() => void act(() => window.desktop.disconnectAccount(row.id, account.connectionId))}>{t("classic.settings.common.disconnect")}</button>}
      </li>)}
    </ul>
    {row.url && <div className="account-url"><span title={row.url}>{row.url}</span><CopyButton text={row.url} label={t("classic.settings.accounts.copyServerUrl")} /></div>}
    {canAdd && (adding
      ? <form className="account-add" onSubmit={add}>
        <input aria-label={t("classic.settings.accounts.label")} autoFocus required maxLength={40} placeholder={t("classic.settings.accounts.labelPlaceholder")} value={label} onChange={event => setLabel(event.target.value)} />
        <button type="button" className="button" onClick={() => setAdding(false)}>{t("classic.settings.common.cancel")}</button>
        <button type="submit" className="button primary" disabled={!signedIn || working || !label.trim()}>{t("classic.settings.common.continueInBrowser")}</button>
      </form>
      : <button type="button" className="link-button" disabled={!signedIn || Boolean(row.pending)} onClick={() => setAdding(true)}>{t("classic.settings.accounts.add")}</button>)}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </div>;
}

/** A waiting browser sign-in: open its page again, cancel, or paste the redirect from another computer. */
export function SignInWaiting({ row }: { row: ConnectorStatus }) {
  const [url, setUrl] = useState("");
  const [other, setOther] = useState(false);
  const [problem, setProblem] = useState("");
  const t = useT();
  if (!row.pending) return null;
  // The code is set in bold inside the sentence, wherever the language puts it.
  const [beforeCode, afterCode] = t("classic.settings.accounts.enterCode").split("{code}");
  return <div className="connector-note sign-in-waiting" role="status">
    {row.pending.code ? <span>{beforeCode}<strong className="connector-code">{row.pending.code}</strong>{afterCode}</span> : <span>{t("classic.settings.accounts.finishInBrowser")}</span>}
    <span className="sign-in-actions">
      {row.pending.url && <button type="button" className="link-button" onClick={() => void window.desktop.reopenSignIn(row.id).catch(error => setProblem(message(error)))}>{t("classic.settings.accounts.openSignIn")}</button>}
      {!row.pending.code && <button type="button" className="link-button" aria-expanded={other} onClick={() => setOther(!other)}>{t("classic.settings.accounts.otherComputer")}</button>}
    </span>
    {other && <form className="account-add" onSubmit={event => { event.preventDefault(); void window.desktop.completeSignIn(row.id, url).then(() => setUrl(""), error => setProblem(message(error))); }}>
      <input aria-label={t("classic.settings.accounts.redirectUrl")} placeholder={t("classic.settings.accounts.redirectPlaceholder")} value={url} onChange={event => setUrl(event.target.value)} spellCheck={false} />
      <button type="submit" className="button" disabled={!url.trim()}>{t("classic.settings.accounts.completeSignIn")}</button>
    </form>}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </div>;
}
