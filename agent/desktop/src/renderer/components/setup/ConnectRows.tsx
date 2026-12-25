import { useState } from "react";
import type { ConnectorStatus } from "../../../shared.js";
import { Button } from "../../ui/index.js";
import { useT } from "../../crew/locales/use-locale.js";
import { useConnectors } from "../Connectors.js";
import { KeyFields, keyNames, openConnectorSettings, signInFailedText } from "../connector-fixes.js";
import { serverBots } from "../ConnectorServers.js";

const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** Working: signed in (or answering with its keys) and on. */
function working(row: ConnectorStatus): boolean {
  if (row.custom) return row.enabled !== false && !row.missingKeys?.length && !row.offReason && row.toolCount !== undefined;
  return Boolean(row.connectionId);
}

/**
 * The connectors an import brought in that need a key or a sign-in, each fixed right here: Connect
 * shows the missing keys in the row (Save and test), or signs in in place; the row then says Connected.
 */
export function ConnectRows({ entries }: { entries: { id: string; name: string }[] }) {
  const { rows } = useConnectors();
  return <>{entries.map((entry) => <ConnectRow key={entry.id} name={entry.name} row={rows.find((row) => row.id === entry.id)} />)}</>;
}

function ConnectRow({ name, row }: { name: string; row: ConnectorStatus | undefined }) {
  const t = useT();
  const [keys, setKeys] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  // Crew: an imported server no bot uses yet asks which bots get it, here in its row (the first bot chosen).
  const askBots = serverBots.useNeeded?.(row) ?? false;
  const [choosing, setChoosing] = useState(false);
  const [skipBots, setSkipBots] = useState(false);
  const needsKeys = Boolean(row?.custom && (row.missingKeys?.length || row.keysRefused) && keyNames(row).length);
  const done = row ? working(row) : false;
  async function connect() {
    if (!row) return;
    // A built-in app that needs its own sign-in app first is set up in its Settings row.
    if (!row.configured) { openConnectorSettings(row.id); return; }
    if (needsKeys) { setKeys(true); return; }
    if (row.custom && askBots && serverBots.Chooser) { setChoosing(true); return; }
    setBusy(true); setProblem("");
    // An imported server arrives switched off: Connect turns it on, which tests it (and signs in when it asks).
    try { if (row.custom) await window.desktop.setConnectorEnabled(row.id, true); else await window.desktop.connect(row.id); }
    catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(false); }
  }
  const failed = row && !row.pending ? signInFailedText(t, row) : null;
  const status = done ? t("cred.connected") : row?.pending ? t("cred.browser") : needsKeys ? t("cred.needsKey") : t("cred.needsSignIn");
  return <div className="setup-connect-row" data-connector={row?.id}>
    <div className="setup-connect">
      <span>{name}</span>
      <span className="setup-connect-state" data-done={done || undefined} role="status">{status}</span>
      {!done && (row?.pending
        ? <Button size="sm" onClick={() => void window.desktop.cancelConnect(row.id).catch(() => {})}>{t("classic.settings.common.cancel")}</Button>
        : !keys && <Button size="sm" disabled={!row || busy} aria-label={`${t("setup.done.connect")} ${name}`} onClick={() => void connect()}>{t("setup.done.connect")}</Button>)}
    </div>
    {keys && row && !done && <KeyFields row={row} onDone={() => setKeys(false)} />}
    {row && serverBots.Chooser && (choosing ? <serverBots.Chooser row={row} action={t("setup.done.connect")} run={() => window.desktop.setConnectorEnabled(row.id, true)} close={() => setChoosing(false)} />
      : row.custom && done && askBots && !skipBots ? <serverBots.Chooser row={row} action={t("onboard.server.giveAccess")} run={async () => {}} close={() => setSkipBots(true)} /> : null)}
    {!keys && !done && (problem || failed || row?.offReason) && <p role="alert" className="setup-problem">{failed ?? (problem || row?.offReason)}</p>}
  </div>;
}
