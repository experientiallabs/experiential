import { useEffect, useId, useState } from "react";
import { Check, Clock, ExternalLink, KeyRound, LogIn, Plug, X } from "lucide-react";
import { cardOutcome, profileChangeId, type PendingCard, type ProfileChange } from "../../../../crew-chat-cards-types.js";
import { connectorDirectory } from "../../../../connector-directory.js";
import type { ToolView } from "../../../events.js";
import { cardsApi, minutesLeft, pendingFor, usePendingCards } from "./pending.js";
import { t, useT } from "../../locales/use-locale.js";
import { Button, Card } from "../../../ui/index.js";
import { openConnectorSettings } from "../../../components/connector-fixes.js";
import { connectInChat } from "../../features/connect/regrant.js";

/** Props every tool card gets from its renderer. `insert` puts text in the message box (Ask again). */
export interface ToolCardProps { tool: ToolView; running: boolean; conversationId: string | null; botName: string; insert?(text: string): void }

const str = (value: unknown) => typeof value === "string" ? value.trim() : "";
const https = (value: unknown) => { const text = str(value); return /^https:\/\//i.test(text) ? text : ""; };

/** A settled card's line; `ended` marks a request that can no longer be answered (it offers Ask again). */
type SettledLine = { text: string; ok: boolean; ended?: boolean };

/** The settled line of a waiting card, read from its tool result; null while it can still be answered. */
function settledLine(tool: ToolView, pending: PendingCard | undefined, running: boolean, done: string): SettledLine | null {
  if (tool.done) {
    const outcome = cardOutcome(tool.output, tool.error);
    switch (outcome) {
      case "saved": case "done": return { text: done, ok: true };
      case "declined": return { text: t("chatui.approval.status.deny"), ok: false };
      case "expired": return { text: t("chatui.cards.expired"), ok: false };
      case "stopped": return { text: t("chatui.cards.stopped"), ok: false };
      default: return { text: tool.output || t("chatui.cards.failed"), ok: false };
    }
  }
  if (pending && !pending.endedAt) return null;
  return running && !pending ? { text: t("chatui.cards.opening"), ok: true } : { text: t("chatui.cards.noLonger"), ok: false, ended: true };
}

/** How a waiting card settled; a request that can no longer be answered offers Ask again, which puts a short message in the message box. */
function Settled({ line, again, pending, insert }: { line: SettledLine; again?: string; pending?: PendingCard; insert?(text: string): void }) {
  const t = useT();
  return <div className="crew-card-actions">
    <p className="crew-card-result">{line.ok ? <Check size={13} aria-hidden /> : <Clock size={13} aria-hidden />}{line.text}</p>
    {line.ended && again && insert && <button type="button" className="crew-card-link" onClick={() => {
      insert(again);
      if (pending?.endedAt) void cardsApi.forgetCard(pending.id).catch(() => {});
    }}>{t("chatui.cards.askAgain")}</button>}
  </div>;
}

function useAction() {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  async function run(action: () => Promise<unknown>) {
    if (busy) return;
    setBusy(true); setProblem("");
    try { await action(); } catch (error) { setProblem((error as Error).message); } finally { setBusy(false); }
  }
  return { busy, problem, run };
}

/** A bot asks for a key or password; the value goes to a private file, never into the chat. */
export function SecretCard({ tool, running, conversationId, botName, insert }: ToolCardProps) {
  const t = useT();
  const pending = pendingFor(usePendingCards(conversationId), tool.name, tool.args);
  const [value, setValue] = useState("");
  const { busy, problem, run } = useAction();
  const fieldId = useId();
  const label = str(tool.args.label) || t("chatui.secret.aKey");
  // A name the bot gave (Stripe API key) keeps its capitals mid-sentence; only the generic "A key" is lowered.
  const inSentence = str(tool.args.label) ? label : label.toLowerCase();
  const where = https(tool.args.where_to_get);
  const settled = settledLine(tool, pending, running, t("chatui.secret.saved", { name: str(tool.args.name) }));
  return <Card aria-label={t("chatui.secret.label")}>
    <div className="crew-card-head"><KeyRound size={14} aria-hidden /><h2>{t("chatui.secret.needs", { name: botName, label })}</h2></div>
    {str(tool.args.why) && <p className="crew-card-body">{str(tool.args.why)}</p>}
    {settled ? <Settled line={settled} pending={pending} insert={insert} again={t("chatui.secret.again", { label: inSentence })} /> : <>
      <form className="crew-card-other" onSubmit={(event) => { event.preventDefault(); if (value.trim() && pending) void run(async () => { await cardsApi.saveSecret(pending.id, value); setValue(""); }); }}>
        <label htmlFor={fieldId} className="sr-only">{label}</label>
        <input id={fieldId} type="password" autoComplete="off" spellCheck={false} value={value} disabled={busy}
          placeholder={t("chatui.secret.paste", { label: inSentence })} onChange={(event) => setValue(event.target.value)} />
        <Button type="submit" size="sm" variant="primary" disabled={busy || !value.trim()}>{t("chatui.secret.save")}</Button>
      </form>
      <p className="crew-card-meta">{t("chatui.secret.note", { name: botName })}</p>
      <div className="crew-card-actions">
        {where && <button type="button" className="crew-card-link" onClick={() => void run(() => cardsApi.openCardLink(where))}>{t("chatui.secret.where")} <ExternalLink size={12} aria-hidden /></button>}
        <span className="flex-1" />
        {pending && <span className="crew-card-meta">{minutesLeft(pending.expiresAt)}</span>}
        <Button size="sm" variant="ghost" disabled={busy || !pending} onClick={() => pending && void run(() => cardsApi.declineCard(pending.id))}>{t("chatui.cards.notNow")}</Button>
      </div>
    </>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </Card>;
}

/** The body of a sign-in request: Open, an optional note, Done and Cancel. Shared by the transcript card and the pinned slot. */
function SignInActions({ card, compact = false }: { card: PendingCard; compact?: boolean }) {
  const t = useT();
  const { busy, problem, run } = useAction();
  const [noting, setNoting] = useState(false);
  const [note, setNote] = useState("");
  const url = https(card.args.url);
  return <>
    {noting && !compact && <textarea className="crew-card-note" aria-label={t("chatui.signIn.noteLabel")} placeholder={t("chatui.signIn.notePlaceholder")} maxLength={2000}
      value={note} onChange={(event) => setNote(event.target.value)} />}
    <div className="crew-card-actions">
      {url && <Button size="sm" variant="ghost" disabled={busy} onClick={() => void run(() => cardsApi.openCardLink(url))}>{t("chatui.files.open")} <ExternalLink size={12} aria-hidden /></Button>}
      {!compact && !noting && <button type="button" className="crew-card-link" onClick={() => setNoting(true)}>{t("chatui.signIn.addNote")}</button>}
      <span className="flex-1" />
      <span className="crew-card-meta">{minutesLeft(card.expiresAt)}</span>
      <Button size="sm" variant="ghost" disabled={busy} onClick={() => void run(() => cardsApi.declineCard(card.id))}>{t("common.cancel")}</Button>
      <Button size="sm" variant="primary" disabled={busy} onClick={() => void run(() => cardsApi.signedIn(card.id, note.trim() || undefined))}>{t("chatui.signIn.done")}</Button>
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </>;
}

/** A bot waits for the user to sign in to a site themselves. */
export function SignInCard({ tool, running, conversationId, botName, insert }: ToolCardProps) {
  const t = useT();
  const pending = pendingFor(usePendingCards(conversationId), tool.name, tool.args);
  const site = str(tool.args.site) || t("chatui.signIn.aSite");
  const settled = settledLine(tool, pending, running, t("chatui.signIn.signedIn", { site }));
  return <Card aria-label={t("chatui.signIn.label")}>
    <div className="crew-card-head"><LogIn size={14} aria-hidden /><h2>{t("chatui.signIn.needed")}</h2></div>
    <p className="crew-card-body">{t("chatui.signIn.needs", { name: botName, site })}{str(tool.args.why) ? ` ${str(tool.args.why)}` : ""}</p>
    {settled ? <Settled line={settled} pending={pending} insert={insert} again={t("chatui.signIn.again", { site })} /> : pending && <>
      <p className="crew-card-meta">{t("chatui.signIn.how")}</p>
      <SignInActions card={pending} />
    </>}
  </Card>;
}

/** Waiting sign-in requests of a conversation, pinned above the transcript. Renders nothing when none wait. */
export function PendingCards({ conversationId, botName }: { conversationId: string | null; botName: string }) {
  const t = useT();
  const cards = usePendingCards(conversationId).filter((card) => card.tool === "request_sign_in" && !card.endedAt);
  if (!cards.length) return null;
  return <div className="crew-card-pinned" role="region" aria-label={t("chatui.signIn.waiting")}>
    {cards.map((card) => <Card key={card.id} aria-label={t("chatui.signIn.to", { site: str(card.args.site) })}>
      <div className="crew-card-head"><LogIn size={14} aria-hidden /><h2>{t("chatui.signIn.needsShort", { name: botName, site: str(card.args.site) || t("chatui.signIn.aSite") })}</h2></div>
      <SignInActions card={card} compact />
    </Card>)}
  </div>;
}

/** The connector id the bot named (an id or a name), or null for an app outside the directory. */
function connectorIdOf(value: string): string | null {
  const lower = value.toLowerCase();
  if (lower === "github" || lower === "slack") return lower;
  return connectorDirectory.find((entry) => entry.id === lower || entry.name.toLowerCase() === lower)?.id ?? null;
}

/** The display name of a connector id from the directory, or the text the bot gave. */
export function connectorLabel(id: string): string {
  if (id === "github") return "GitHub";
  if (id === "slack") return "Slack";
  return connectorDirectory.find((entry) => entry.id === id || entry.name.toLowerCase() === id.toLowerCase())?.name ?? id;
}

/** A bot suggests connecting an app so it can work with it directly. */
export function ConnectorCard({ tool, botName, botId, dismissed, dismiss }: ToolCardProps & { botId?: string; dismissed: boolean; dismiss(): void }) {
  const t = useT();
  const { busy, problem, run } = useAction();
  const [done, setDone] = useState<"connected" | "stopped" | null>(null);
  if (dismissed || tool.error) return null;
  const app = connectorLabel(str(tool.args.connector));
  const id = connectorIdOf(str(tool.args.connector));
  // Connect signs in right here and lets this bot use it; an app outside the directory opens Settings to add it.
  const connect = () => run(async () => {
    if (!id) { await cardsApi.openConnectors(); return; }
    const outcome = await connectInChat(id, botId ?? null, openConnectorSettings);
    if (outcome !== "settings") setDone(outcome);
  });
  return <Card aria-label={t("chatui.connector.label", { app })}>
    <div className="crew-card-head"><Plug size={14} aria-hidden /><h2>{t("chatui.connector.title", { app, name: botName })}</h2></div>
    {str(tool.args.why) && <p className="crew-card-body">{str(tool.args.why)}</p>}
    {done === "connected" ? <p className="crew-card-result" role="status"><Check size={13} aria-hidden />{botId ? t("cred.botCanUse", { bot: botName }) : t("cred.connected")}</p>
      : <div className="crew-card-actions">
        <span className="flex-1" />
        <Button size="sm" variant="ghost" onClick={dismiss}>{t("chatui.cards.notNow")}</Button>
        <Button size="sm" variant="primary" disabled={busy} onClick={() => void connect()}>{busy ? t("sharing.connect.waiting") : t("chatui.connector.connect")}</Button>
      </div>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </Card>;
}

/** A short notice from the bot, dismissable. */
export function NoticeCard({ title, body, dismissed, dismiss }: { title: string; body: string; dismissed: boolean; dismiss(): void }) {
  const t = useT();
  if (dismissed) return null;
  return <Card aria-label={t("chatui.notice.label")}>
    <div className="crew-card-head"><h2>{title}</h2>
      <button type="button" className="icon-button ms-auto" aria-label={t("chatui.question.dismiss")} title={t("chatui.question.dismiss")} onClick={dismiss}><X size={14} /></button></div>
    <p className="crew-card-body">{body}</p>
  </Card>;
}

/** A bot changed its own setup (a skill, its profile, its model): what changed, with Undo when the change can be undone. */
export function AppliedChangeCard({ botName, summary, details, undo, undone: wasUndone = false }: {
  botName: string; summary: string; details?: string; undo?(): Promise<void>;
  /** The change was already undone (kept across restarts). */
  undone?: boolean;
}) {
  const t = useT();
  const { busy, problem, run } = useAction();
  const [undone, setUndone] = useState(wasUndone);
  useEffect(() => { if (wasUndone) setUndone(true); }, [wasUndone]);
  return <Card aria-label={t("chatui.change.label")}>
    <p className="crew-card-body">{botName} {summary}</p>
    {details && <details className="crew-card-details"><summary>{t("chatui.handoff.details")}</summary><pre className="crew-card-args">{details}</pre></details>}
    {undone ? <p className="crew-card-result">{t("chatui.change.undone")}</p> : undo && <div className="crew-card-actions"><span className="flex-1" />
      <Button size="sm" variant="ghost" disabled={busy} onClick={() => void run(async () => { await undo(); setUndone(true); })}>{t("chatui.putback.undo")}</Button></div>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </Card>;
}

/** Locale keys of the profile fields a change names. */
const FIELD_LABELS: Record<string, string> = { role: "chatui.change.role", personality: "chatui.change.personality" };

/** The Details text of a profile change: each field before and after. */
export function profileChangeDetails(change: Pick<ProfileChange, "before" | "after">): string {
  return Object.keys(change.after).map((field) => {
    const before = change.before[field as keyof ProfileChange["before"]] || t("chatui.change.empty");
    const after = change.after[field as keyof ProfileChange["after"]] || t("chatui.change.empty");
    return t("chatui.change.field", { field: FIELD_LABELS[field] ? t(FIELD_LABELS[field]!) : field, before, after });
  }).join("\n\n");
}

/** A bot changed its own role or standing instructions (`update_my_profile`): what changed, with Undo that survives a restart. */
export function ProfileChangeCard({ tool, botName, nameOf }: { tool: ToolView; botName: string; /** The name of the bot that made the change. */ nameOf?(botId: string): string | undefined }) {
  const t = useT();
  const id = tool.done && !tool.error ? profileChangeId(tool.output) : null;
  const [change, setChange] = useState<ProfileChange | null>(null);
  useEffect(() => {
    setChange(null);
    if (!id) return;
    let current = true;
    cardsApi.profileChange(id).then((value) => { if (current) setChange(value); }, () => {});
    return () => { current = false; };
  }, [id]);
  if (!id) return null;
  return <AppliedChangeCard botName={(change && nameOf?.(change.botId)) || botName} summary={t("chatui.change.profile")} undone={change?.undone ?? false}
    details={change ? profileChangeDetails(change) : undefined}
    undo={change ? async () => { setChange(await cardsApi.undoProfileChange(change.id)); } : undefined} />;
}
