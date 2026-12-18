import { useCallback, useEffect, useState } from "react";
import { Copy } from "lucide-react";
import type { BotApiApi, BotApiMinted, BotApiView } from "../../../../main/crew-features/botapi.js";
import type { CrewBot } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { Button, IconButton, Switch } from "../../../ui/index.js";
import { t, useT } from "../../locales/use-locale.js";

const api = crewFeature<BotApiApi>("botapi");
type Call = BotApiView["calls"][number];

const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error)).replace(/^Error invoking remote method '[^']+': (?:Error: )?/, "");

/** "just now", "5 min ago", "3 h ago", or the date. */
export function ago(at: number, now = Date.now()): string {
  const seconds = Math.max(0, Math.round((now - at) / 1000));
  if (seconds < 60) return t("sharing.time.justNow");
  if (seconds < 3600) return t("sharing.time.minutes", { count: Math.floor(seconds / 60) });
  if (seconds < 86_400) return t("sharing.time.hours", { count: Math.floor(seconds / 3600) });
  return new Date(at).toLocaleDateString();
}

const size = (bytes: number) => bytes < 1024 ? `${bytes} B` : `${Math.round(bytes / 1024)} KB`;

/** What one call-log line says: the outcome in words, never the message. */
export function callWords(call: Call): string {
  const changes: Record<string, string> = { on: "on", off: "off", "new-key": "newKey", "as-you-on": "asYouOn", "as-you-off": "asYouOff", retry: "retry" };
  if (call.change) return changes[call.change] ? t(`sharing.botapi.change.${changes[call.change]}`) : call.change;
  const words: Record<number, string> = { 200: "replied", 202: "working", 400: "unreadable", 401: "wrongKey", 404: "notFound", 409: "busy", 413: "tooLarge", 415: "unreadable", 429: "limited", 502: "failed", 503: "signedOut" };
  return words[call.status] ? t(`sharing.botapi.status.${words[call.status]}`) : t("sharing.botapi.status.failedCode", { status: String(call.status) });
}

/** "3 calls, last 5 min ago". */
export function callsLine(view: Pick<BotApiView, "callCount" | "lastCalledAt">, now = Date.now()): string {
  if (!view.callCount || view.lastCalledAt === null) return t("sharing.botapi.noCalls");
  return t("sharing.botapi.calls", { count: view.callCount, when: ago(view.lastCalledAt, now) });
}

/** The call's words with its repeat count: "Replied (3)". */
const callLabel = (call: Call) => `${callWords(call)}${call.repeats && call.repeats > 1 ? ` (${call.repeats})` : ""}`;

function Toggle({ label, checked, disabled, change }: { label: string; checked: boolean; disabled: boolean; change: (on: boolean) => void }) {
  return <Switch label={label} checked={checked} disabled={disabled} onChange={(event) => change(event.target.checked)} />;
}

/** The API tab of a bot's profile: the switch, the key once with its curl command, "acts as you", and the call log. */
export function ApiTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const [state, setState] = useState<BotApiView | null>(null);
  const [minted, setMinted] = useState<BotApiMinted | null>(null);
  const [busy, setBusy] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");
  const load = useCallback(() => void api.view(bot.id).then(setState, (failure) => setError(messageOf(failure))), [bot.id]);
  useEffect(() => { setMinted(null); setState(null); load(); }, [load]);
  useCrewFeatureEvent("botapi", "calls", load);

  async function change(action: () => Promise<BotApiView | BotApiMinted>) {
    setBusy(true); setError(""); setConfirming(false);
    try {
      const next = await action();
      setState(next);
      setMinted("key" in next ? next : null);
    } catch (failure) { setError(messageOf(failure)); }
    finally { setBusy(false); }
  }
  const copy = (text: string) => void window.desktop.copyText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); }, () => setError(t("sharing.botapi.copyFailed")));

  const on = state?.enabled === true;
  return <section aria-label={t("sharing.botapi.title")} className="flex flex-col gap-3">
    <div className="flex items-center gap-4">
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <strong className="text-[13px] font-medium text-ink">{t("sharing.botapi.title")}</strong>
        <span className="text-xs leading-5 text-muted">{t("sharing.botapi.line", { name: bot.name })}</span>
      </div>
      <Toggle label={t("sharing.botapi.switch")} checked={on} disabled={!state || busy} change={(next) => void change(() => api.setEnabled(bot.id, next))} />
    </div>
    {state?.problem && <p role="alert" className="text-xs text-danger">{state.problem}</p>}
    {on && <>
      {minted ? <div className="flex flex-col gap-2">
        <div className="share-code">
          <pre dir="ltr" aria-label={t("sharing.botapi.command")} className="share-code-line">{minted.curl}</pre>
          <IconButton size={24} label={t("sharing.botapi.copyCommand")} title={copied ? t("sharing.copied") : t("sharing.copy")} icon={<Copy size={14} />} onClick={() => copy(minted.curl)} />
        </div>
        <p className="text-xs font-medium text-ink-soft">{t("sharing.botapi.copyNow")}</p>
      </div> : <p className="text-xs text-muted">{t("sharing.botapi.shownOnce")}</p>}
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
        <dt className="text-muted">{t("sharing.botapi.address")}</dt><dd className="min-w-0 truncate font-mono text-xs" title={state.url ?? ""}>{state.url ?? t("sharing.botapi.notListening")}</dd>
        <dt className="text-muted">{t("sharing.botapi.port")}</dt><dd>{t("sharing.botapi.portLine", { port: state.port === null || state.port === undefined ? t("sharing.botapi.none") : String(state.port) })}</dd>
      </dl>
      <div className="flex items-center gap-4 border-t border-[var(--color-line)] pt-3">
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="text-[13px] font-medium">{t("sharing.botapi.asYou")}</span>
          <span className={`text-xs leading-5 ${state.actsAsYou ? "text-warning" : "text-muted"}`}>{state.actsAsYou ? t("sharing.botapi.asYouOn", { name: bot.name }) : t("sharing.botapi.asYouOff")}</span>
        </div>
        <Toggle label={t("sharing.botapi.asYou")} checked={state.actsAsYou} disabled={busy} change={(next) => void change(() => api.setActsAsYou(bot.id, next))} />
      </div>
      <div className="flex flex-wrap items-center gap-2 border-t border-[var(--color-line)] pt-3">
        {confirming ? <>
          <span className="text-xs text-muted">{t("sharing.botapi.replaceLine")}</span>
          <Button size="sm" variant="danger" disabled={busy} onClick={() => void change(() => api.newKey(bot.id))}>{t("sharing.botapi.replace")}</Button>
          <Button size="sm" onClick={() => setConfirming(false)}>{t("common.cancel")}</Button>
        </> : <Button size="sm" disabled={busy} onClick={() => setConfirming(true)}>{t("sharing.settings.newKey")}</Button>}
      </div>
    </>}
    {state && state.calls.length > 0 && <CallLog state={state} busy={busy} retry={(message) => void change(() => api.retry(bot.id, message))} />}
    {error && <p role="alert" className="text-xs text-danger">{error}</p>}
    {view.activity({ kind: "bot", id: bot.id }).awaitingApproval && on && <p className="text-xs text-muted">{t("sharing.botapi.waiting", { name: bot.name })}</p>}
  </section>;
}

function CallLog({ state, busy, retry }: { state: BotApiView; busy: boolean; retry: (message: string) => void }) {
  const t = useT();
  return <div className="flex flex-col gap-1.5 border-t border-[var(--color-line)] pt-3">
    <span className="text-xs font-medium text-muted" aria-label={t("sharing.botapi.callCount")}>{callsLine(state)}</span>
    <ul aria-label={t("sharing.botapi.callsLabel")} className="flex flex-col">
      {state.calls.map((call) => <li key={call.id} className="flex min-h-8 items-center gap-2 text-xs">
        <span className={`min-w-0 flex-1 ${call.change ? "text-muted" : ""}`}>
          {call.asYou ? t("sharing.botapi.asYouCall", { call: callLabel(call) }) : callLabel(call)}
        </span>
        {call.retry && call.message && <Button size="sm" variant="ghost" className="flex-none" disabled={busy} onClick={() => retry(call.message!)}>{t("sharing.botapi.retry")}</Button>}
        {!call.change && <span className="flex-none text-xs tabular-nums text-muted">{call.status}{call.bytes ? ` · ${size(call.bytes)}` : ""}</span>}
        <span className="w-16 flex-none text-end text-muted">{ago(call.at)}</span>
      </li>)}
    </ul>
  </div>;
}
