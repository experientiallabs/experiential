import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { X } from "lucide-react";
import type { ConnectorId, ConnectorStatus } from "../../shared.js";
import { Button, IconButton } from "../ui/index.js";
import { useT } from "../crew/locales/use-locale.js";
import { openSettings } from "./SettingsDialog.js";

/**
 * Setting up a credential where the person already is: the keys a custom server is missing, a sign-in
 * started in place, the line a chat shows for a connector it went without, and opening Settings at one
 * connector's row. Shared by the classic app and Crew.
 */

const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

let focused: ConnectorId | null = null;
/** Opens Settings > Connectors at this connector's row (scrolled to it; a server missing its key opens its key form). */
export function openConnectorSettings(id: ConnectorId): void {
  focused = id;
  openSettings("connectors");
}
/** True once for the row Settings was opened at; the row scrolls itself into view. */
export function useConnectorFocus(id: ConnectorId): { ref: React.RefObject<HTMLLIElement | null>; focus: boolean } {
  const ref = useRef<HTMLLIElement | null>(null);
  const [focus] = useState(() => focused === id);
  useEffect(() => {
    if (!focus) return;
    focused = null;
    ref.current?.scrollIntoView({ block: "center" });
  }, [focus]);
  return { ref, focus };
}

/** An Authorization header given only the key gets its Bearer scheme; any other value is sent as typed. */
export function withScheme(name: string, value: string): string {
  const trimmed = value.trim();
  return name.toLowerCase() === "authorization" && trimmed && !/\s/.test(trimmed) ? `Bearer ${trimmed}` : value;
}

/** The names a custom server asks for: the ones saved blank, else the ones it refused, else every saved one. */
export function keyNames(row: ConnectorStatus): string[] {
  const server = row.server;
  if (!server) return [];
  if (row.missingKeys?.length) return row.missingKeys;
  if (row.keysRefused?.names.length) return row.keysRefused.names;
  return server.transport === "stdio" ? server.envNames : server.headerNames;
}

/** Saves the given header or variable values (blank keeps the saved one) and tests the server again. */
export async function saveKeys(row: ConnectorStatus, values: Record<string, string>): Promise<ConnectorStatus> {
  const server = row.server!;
  const saved = server.transport === "stdio" ? server.envNames : server.headerNames;
  const rows = Object.fromEntries(saved.map((name) => [name, values[name] ? withScheme(name, values[name]!) : ""]));
  const base = { name: row.name, timeoutMs: server.timeoutMs, resultLimit: server.resultLimit };
  const spec = server.transport === "stdio" ? { ...base, transport: "stdio" as const, command: server.command, args: server.args, env: rows }
    : { ...base, transport: server.transport, url: server.url, headers: rows };
  return window.desktop.updateCustomServer(row.id, spec);
}

/** One password field per missing key and Save and test, on one line with the row; no card of its own. */
export function KeyFields({ row, onDone }: { row: ConnectorStatus; onDone(status: ConnectorStatus): void }) {
  const t = useT();
  const names = keyNames(row);
  const [values, setValues] = useState<Record<string, string>>({});
  const [working, setWorking] = useState(false);
  const [problem, setProblem] = useState("");
  const id = useId();
  async function submit(event: FormEvent) {
    event.preventDefault();
    setWorking(true); setProblem("");
    try {
      const status = await saveKeys(row, values);
      if (status.enabled === false && status.offReason) setProblem(status.offReason);
      else onDone(status);
    } catch (error) { setProblem(message(error)); }
    finally { setWorking(false); }
  }
  return <form className="key-fields" aria-label={t("cred.addKey")} onSubmit={(event) => void submit(event)}>
    {names.map((name, index) => <label key={name} className="key-field" htmlFor={`${id}-${index}`}>
      <span>{name}</span>
      <input id={`${id}-${index}`} type="password" autoComplete="off" spellCheck={false} autoFocus={index === 0} placeholder={t("cred.keyPlaceholder")}
        value={values[name] ?? ""} onChange={(event) => setValues((current) => ({ ...current, [name]: event.target.value }))} />
    </label>)}
    <div className="key-fields-actions">
      <Button type="submit" size="sm" variant="primary" disabled={working || !names.some((name) => values[name]?.trim())}>
        {working ? t("classic.settings.common.testing") : t("classic.settings.common.saveAndTest")}</Button>
    </div>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </form>;
}

/** The line a connector's failed sign-in leaves, in the window's language. */
export function signInFailedText(t: ReturnType<typeof useT>, row: ConnectorStatus): string | null {
  return row.signInFailed === "declined" ? t("cred.declined", { name: row.name }) : row.signInFailed === "failed" ? t("cred.failed", { name: row.name }) : null;
}

type Missing = { id: ConnectorId; name: string; signedOut: boolean };

/**
 * A run went without some of its connectors: one line each, with Reconnect for a sign-in that ended
 * (it signs in again in place) and the connector's settings for one that did not answer. `reconnected`
 * lets the app give the chat that lost it the new sign-in.
 */
export function UnavailableConnectors({ reconnected }: { reconnected?(conversationId: string | null, id: ConnectorId): Promise<void> }) {
  const t = useT();
  const [items, setItems] = useState<(Missing & { conversationId: string | null; state?: "busy" | "done"; problem?: string })[]>([]);
  useEffect(() => window.desktop.onEvent((event) => {
    if (event.type !== "connectors-unavailable") return;
    setItems((current) => [...current.filter((item) => !event.connectors.some((entry) => entry.id === item.id)),
      ...event.connectors.map((entry) => ({ ...entry, conversationId: event.conversationId }))]);
  }), []);
  const update = (id: ConnectorId, patch: Partial<(typeof items)[number]>) => setItems((current) => current.map((item) => item.id === id ? { ...item, ...patch } : item));
  const drop = (id: ConnectorId) => setItems((current) => current.filter((item) => item.id !== id));
  async function reconnect(item: (typeof items)[number]) {
    update(item.id, { state: "busy", problem: undefined });
    try {
      await window.desktop.connect(item.id);
      const status = (await window.desktop.connectors()).find((row) => row.id === item.id);
      if (!status?.connectionId || status.signInFailed) { update(item.id, { state: undefined, problem: status ? signInFailedText(t, status) ?? undefined : undefined }); return; }
      await reconnected?.(item.conversationId, item.id);
      update(item.id, { state: "done" });
      setTimeout(() => drop(item.id), 5000);
    } catch (error) { update(item.id, { state: undefined, problem: message(error) }); }
  }
  if (!items.length) return null;
  return <div className="connector-unavailable" role="region" aria-label={t("cred.check", { name: items.map((item) => item.name).join(", ") })}>
    {items.map((item) => <div key={item.id} className="connector-unavailable-line" data-connector={item.id}>
      <span className="flex-1" role="status">{item.state === "done" ? t("cred.reconnected", { name: item.name })
        : item.problem ?? (item.state === "busy" ? t("cred.browser") : t(item.signedOut ? "cred.signedOut" : "cred.noAnswer", { name: item.name }))}</span>
      {item.state !== "done" && (item.signedOut
        ? <Button size="sm" variant="primary" disabled={item.state === "busy"} onClick={() => void reconnect(item)}>{t("cred.reconnect", { name: item.name })}</Button>
        : <Button size="sm" onClick={() => openConnectorSettings(item.id)}>{t("cred.check", { name: item.name })}</Button>)}
      {item.state === "busy" && <Button size="sm" variant="ghost" onClick={() => void window.desktop.cancelConnect(item.id).catch(() => {})}>{t("classic.settings.common.cancel")}</Button>}
      <IconButton size={24} label={t("cred.dismiss")} icon={<X size={14} />} onClick={() => drop(item.id)} />
    </div>)}
  </div>;
}
