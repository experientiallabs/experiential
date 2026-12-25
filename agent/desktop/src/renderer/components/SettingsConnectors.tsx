import { useId, useState } from "react";
import { Check, Search } from "lucide-react";
import { connectorCategories, type ConnectorCategory } from "../../connector-directory.js";
import type { ConnectorStatus } from "../../shared.js";
import { ConnectorAccounts, SignInWaiting, ToolGrantList, useToolGrants } from "./ConnectorAccounts.js";
import { ConnectorServers } from "./ConnectorServers.js";
import { signInFailedText, useConnectorFocus } from "./connector-fixes.js";
import { ConnectorMark } from "./Connectors.js";
import { Menu, useMenu } from "../ui/index.js";
import { fill, useSheetText } from "./settings-text.js";
import { useT } from "../crew/locales/use-locale.js";

const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

function ConnectorCard({ row, signedIn, connected: listed }: { row: ConnectorStatus; signedIn: boolean; connected?: boolean }) {
  const [setup, setSetup] = useState(false);
  const [clientId, setClientId] = useState("");
  const [problem, setProblem] = useState("");
  const [working, setWorking] = useState(false);
  const fieldId = useId();
  const grants = useToolGrants({ provider: row.id });
  const menu = useMenu();
  const t = useT();
  const { ref } = useConnectorFocus(row.id);
  async function act(action: () => Promise<unknown>) {
    setWorking(true); setProblem("");
    try { await action(); setSetup(false); }
    catch (error) { setProblem(message(error)); }
    finally { setWorking(false); }
  }
  function connect() {
    if (!row.configured && !setup) { setSetup(true); return; }
    void act(() => window.desktop.connect(row.id, setup ? clientId.trim() : undefined));
  }
  const connected = Boolean(row.label) || Boolean(row.accounts?.length);
  const signedOut = connected && !row.label;
  const failed = row.pending ? null : signInFailedText(t, row);
  // A signed-out account says so on its own line (ConnectorAccounts); the card does not repeat it.
  // A sign-in that did not finish says so in words, not as the provider's raw error.
  const shownProblem = failed ? "" : problem || (listed && row.accounts?.some(entry => entry.signedOut) ? "" : row.problem);
  return <li ref={ref} className="connector-card" data-connector={row.id} data-state={row.pending ? "pending" : connected ? "connected" : "available"}>
    <div className="connector-card-main">
      <ConnectorMark id={row.id} name={row.name} />
      <div className="connector-copy">
        <strong>{row.name}</strong>
        <p>{row.description}</p>
        {row.label && !listed && <small className="connector-account"><Check size={12} aria-hidden />{row.label}</small>}
        {row.kind === "slack" && row.configured && !connected && !row.pending && signedIn && !setup &&
          <details className="connector-options"><summary>{t("classic.settings.connectors.advanced")}</summary>
            <button type="button" disabled={working} onClick={() => { setProblem(""); setSetup(true); }}>{t("classic.settings.connectors.otherSlackClient")}</button>
          </details>}
      </div>
      <div className="connector-actions">
        {row.pending ? <button type="button" className="button" onClick={() => void window.desktop.cancelConnect(row.id).catch((e: Error) => setProblem(message(e)))}>{t("classic.settings.common.cancel")}</button> :
          connected || row.problem ? <>
            <button type="button" className="button" aria-label={t("classic.settings.connectors.manageNamed", { name: row.name })} aria-haspopup="menu" aria-expanded={menu.anchor !== null} onClick={event => menu.toggle(event.currentTarget)}>{t("classic.settings.connectors.manage")}</button>
            {menu.anchor && <Menu label={t("classic.settings.connectors.manageNamed", { name: row.name })} anchor={menu.anchor} close={menu.close} align="end" entries={[
              { id: "test", label: t("classic.settings.common.test"), disabled: working || !signedIn || signedOut, run: () => void act(() => window.desktop.testConnector(row.id)) },
              { id: "reconnect", label: t("classic.settings.common.reconnect"), disabled: working || !signedIn, run: connect },
              ...(row.kind === "remote" && connected ? [{ id: "apps", label: t("classic.settings.common.showApps"), checked: row.showAppsInChat === true,
                run: () => void act(() => window.desktop.setConnectorOptions(row.id, { showAppsInChat: row.showAppsInChat !== true })) },
            { id: "read-only", label: t("classic.settings.common.readOnly"), hint: t("classic.settings.common.readOnlyHint"), checked: row.readOnlyByUser === true,
              run: () => void act(() => window.desktop.setConnectorOptions(row.id, { readOnly: row.readOnlyByUser !== true })) }] : []),
              { kind: "separator" as const, id: "separator" },
              { id: "disconnect", label: t("classic.settings.common.disconnect"), danger: true, disabled: working, run: () => void act(() => window.desktop.disconnect(row.id)) },
            ]} />}
          </> :
          <button className="button" type="button" disabled={!signedIn || working || setup} aria-label={t("classic.settings.connectors.connectNamed", { name: row.name })} onClick={connect}>{t("classic.settings.connectors.connect")}</button>}
      </div>
    </div>
    <SignInWaiting row={row} />
    {setup && !row.pending && !connected && <form className="connector-setup" onSubmit={event => { event.preventDefault(); connect(); }}>
      <label htmlFor={fieldId}>{t("classic.settings.connectors.clientId", { name: row.name })}</label>
      <input id={fieldId} autoFocus required value={clientId} onChange={event => setClientId(event.target.value)} autoComplete="off" spellCheck={false} />
      <div><button className="button" type="button" onClick={() => { setClientId(""); setSetup(false); }}>{t("classic.settings.common.cancel")}</button><button className="button primary" type="submit" disabled={!signedIn || !clientId.trim() || working}>{t("classic.settings.common.continueInBrowser")}</button></div>
    </form>}
    {listed && <ConnectorAccounts row={row} signedIn={signedIn} canAdd={connected && !row.pending} />}
    {listed && (row.toolCount ?? 0) > 40 && <p className="connector-note">{t("classic.settings.connectors.toolSearch", { count: row.toolCount ?? 0 })}</p>}
    {listed && <ToolGrantList grants={grants} />}
    {shownProblem && <p role="alert" className="connector-note connector-problem">{shownProblem}</p>}
    {failed && <p role="alert" className="connector-note connector-problem">{failed}</p>}
  </li>;
}

const categoryOf = (row: ConnectorStatus): ConnectorCategory =>
  row.kind === "github" ? "development" : row.kind === "slack" ? "productivity" : (row.category as ConnectorCategory | undefined) ?? "productivity";

export function ConnectorSettings({ rows, signedIn, problem }: { rows: ConnectorStatus[]; signedIn: boolean; problem: string }) {
  const text = useSheetText();
  const t = useT();
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<ConnectorCategory | "all">("all");
  const needle = query.trim().toLowerCase();
  const matches = (row: ConnectorStatus) => !needle || [row.name, row.description, row.url ?? ""].some(text => text.toLowerCase().includes(needle));
  const directory = rows.filter(row => !row.custom);
  const active = directory.filter(row => row.label || row.accounts?.length || row.pending || row.problem);
  const attention = rows.some(row => row.custom && (row.missingKeys?.length || row.keysRefused || row.offReason || row.problem));
  const available = directory.filter(row => !active.includes(row) && matches(row) && (category === "all" || categoryOf(row) === category));
  return <section className="connector-panel" aria-label={t("classic.settings.connectors.panel")}>
    {!signedIn && <p className="settings-lede">{text.connectorsSignIn}</p>}
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    {active.length > 0 && <section className="connector-group" aria-labelledby="connectors-connected">
      <h4 id="connectors-connected">{text.connectorsConnected}</h4>
      <ul className="connector-list" aria-label={t("classic.settings.connectors.connectedList")}>{active.map(row => <ConnectorCard key={row.id} row={row} signedIn={signedIn} connected />)}</ul>
    </section>}
    {/* A server of yours that needs a key or failed comes first, where Settings opens; otherwise search first. */}
    {attention && <ConnectorServers rows={rows} signedIn={signedIn} />}
    {/* Search first: the directory is a plain list under its search; your own servers come after it. */}
    <section className="connector-group" aria-labelledby="connectors-browse">
      <div className="connector-browse-heading">
        <h4 id="connectors-browse">{text.browseConnectors}</h4>
      </div>
      <div className="connector-filters">
        <label className="connector-search"><Search size={14} aria-hidden /><input type="search" aria-label={text.searchConnectors} placeholder={text.searchConnectors} value={query} onChange={event => setQuery(event.target.value)} /></label>
        <div className="connector-categories" role="group" aria-label={text.filterCategory}>
          {(["all", ...Object.keys(connectorCategories)] as const).map(key => <button key={key} type="button" aria-pressed={category === key}
            onClick={() => setCategory(key as ConnectorCategory | "all")}>{key === "all" ? text.allCategories : connectorCategories[key as ConnectorCategory]}</button>)}
        </div>
      </div>
      {available.length ? <ul className="connector-list" aria-label={t("classic.settings.connectors.list")}>{available.map(row => <ConnectorCard key={row.id} row={row} signedIn={signedIn} />)}</ul>
        : <p className="settings-empty" role="status">{needle ? fill(text.noConnectorMatch, { query: query.trim() }) : text.allConnected}</p>}
    </section>
    {!attention && <ConnectorServers rows={rows} signedIn={signedIn} />}
  </section>;
}
