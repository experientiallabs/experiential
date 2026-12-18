import { useEffect, useId, useState } from "react";
import { Check, Clock, ExternalLink, KeyRound, LogIn, Plug, X } from "lucide-react";
import { cardOutcome, profileChangeId, type PendingCard, type ProfileChange } from "../../../../crew-chat-cards-types.js";
import { connectorDirectory } from "../../../../connector-directory.js";
import type { ToolView } from "../../../events.js";
import { cardsApi, minutesLeft, pendingFor, usePendingCards } from "./pending.js";

/** Props every tool card gets from its renderer. `insert` puts text in the message box (Ask again). */
export interface ToolCardProps { tool: ToolView; running: boolean; conversationId: string | null; botName: string; insert?(text: string): void }

const str = (value: unknown) => typeof value === "string" ? value.trim() : "";
const https = (value: unknown) => { const text = str(value); return /^https:\/\//i.test(text) ? text : ""; };

/** The settled line of a waiting card, read from its tool result; null while it can still be answered. */
function settledLine(tool: ToolView, pending: PendingCard | undefined, running: boolean, done: string): { text: string; ok: boolean } | null {
  if (tool.done) {
    const outcome = cardOutcome(tool.output, tool.error);
    switch (outcome) {
      case "saved": case "done": return { text: done, ok: true };
      case "declined": return { text: "Declined", ok: false };
      case "expired": return { text: "Expired. No answer in time.", ok: false };
      case "stopped": return { text: "Cancelled. The turn stopped.", ok: false };
      default: return { text: tool.output || "This request did not go through.", ok: false };
    }
  }
  if (pending && !pending.endedAt) return null;
  return running && !pending ? { text: "Opening the request...", ok: true } : { text: NO_LONGER_WAITING, ok: false };
}

const NO_LONGER_WAITING = "No longer waiting";

/** How a waiting card settled; a request that can no longer be answered offers Ask again, which puts a short message in the message box. */
function Settled({ line, again, pending, insert }: { line: { text: string; ok: boolean }; again?: string; pending?: PendingCard; insert?(text: string): void }) {
  return <div className="crew-card-actions">
    <p className="crew-card-result">{line.ok ? <Check size={13} aria-hidden /> : <Clock size={13} aria-hidden />}{line.text}</p>
    {line.text === NO_LONGER_WAITING && again && insert && <button type="button" className="crew-card-link" onClick={() => {
      insert(again);
      if (pending?.endedAt) void cardsApi.forgetCard(pending.id).catch(() => {});
    }}>Ask again</button>}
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
  const pending = pendingFor(usePendingCards(conversationId), tool.name, tool.args);
  const [value, setValue] = useState("");
  const { busy, problem, run } = useAction();
  const fieldId = useId();
  const label = str(tool.args.label) || "A key";
  const where = https(tool.args.where_to_get);
  const settled = settledLine(tool, pending, running, `Saved securely as .secrets/${str(tool.args.name)}`);
  return <section className="crew-card" aria-label="Key request">
    <div className="crew-card-head"><KeyRound size={14} aria-hidden /><h2>{botName} needs {label}</h2></div>
    {str(tool.args.why) && <p className="crew-card-body">{str(tool.args.why)}</p>}
    {settled ? <Settled line={settled} pending={pending} insert={insert} again={`Please ask me for ${label.toLowerCase()} again.`} /> : <>
      <form className="crew-card-other" onSubmit={(event) => { event.preventDefault(); if (value.trim() && pending) void run(async () => { await cardsApi.saveSecret(pending.id, value); setValue(""); }); }}>
        <label htmlFor={fieldId} className="sr-only">{label}</label>
        <input id={fieldId} type="password" autoComplete="off" spellCheck={false} value={value} disabled={busy}
          placeholder={`Paste ${label.toLowerCase()}`} onChange={(event) => setValue(event.target.value)} />
        <button type="submit" className="button primary" disabled={busy || !value.trim()}>Save securely</button>
      </form>
      <p className="crew-card-meta">Saved to a file in this chat's folder that only you can read. {botName} gets the file's name, not the key.</p>
      <div className="crew-card-actions">
        {where && <button type="button" className="crew-card-link" onClick={() => void run(() => cardsApi.openCardLink(where))}>Where to get this key <ExternalLink size={12} aria-hidden /></button>}
        <span className="flex-1" />
        {pending && <span className="crew-card-meta">{minutesLeft(pending.expiresAt)}</span>}
        <button type="button" className="button" disabled={busy || !pending} onClick={() => pending && void run(() => cardsApi.declineCard(pending.id))}>Not now</button>
      </div>
    </>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}

/** The body of a sign-in request: Open, an optional note, Done and Cancel. Shared by the transcript card and the pinned slot. */
function SignInActions({ card, compact = false }: { card: PendingCard; compact?: boolean }) {
  const { busy, problem, run } = useAction();
  const [noting, setNoting] = useState(false);
  const [note, setNote] = useState("");
  const url = https(card.args.url);
  return <>
    {noting && !compact && <textarea className="crew-card-note" aria-label="Note for the bot" placeholder="Anything the bot should know" maxLength={2000}
      value={note} onChange={(event) => setNote(event.target.value)} />}
    <div className="crew-card-actions">
      {url && <button type="button" className="button" disabled={busy} onClick={() => void run(() => cardsApi.openCardLink(url))}>Open <ExternalLink size={12} aria-hidden /></button>}
      {!compact && !noting && <button type="button" className="crew-card-link" onClick={() => setNoting(true)}>Add a note</button>}
      <span className="flex-1" />
      <span className="crew-card-meta">{minutesLeft(card.expiresAt)}</span>
      <button type="button" className="button" disabled={busy} onClick={() => void run(() => cardsApi.declineCard(card.id))}>Cancel</button>
      <button type="button" className="button primary" disabled={busy} onClick={() => void run(() => cardsApi.signedIn(card.id, note.trim() || undefined))}>Done</button>
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </>;
}

/** A bot waits for the user to sign in to a site themselves. */
export function SignInCard({ tool, running, conversationId, botName, insert }: ToolCardProps) {
  const pending = pendingFor(usePendingCards(conversationId), tool.name, tool.args);
  const site = str(tool.args.site) || "a site";
  const settled = settledLine(tool, pending, running, `Signed in to ${site}`);
  return <section className="crew-card" aria-label="Sign-in request">
    <div className="crew-card-head"><LogIn size={14} aria-hidden /><h2>Sign in needed</h2></div>
    <p className="crew-card-body">{botName} needs you to sign in to {site}.{str(tool.args.why) ? ` ${str(tool.args.why)}` : ""}</p>
    {settled ? <Settled line={settled} pending={pending} insert={insert} again={`Please ask me to sign in to ${site} again.`} /> : pending && <>
      <p className="crew-card-meta">You type the password into the page yourself. Press Done when you are signed in.</p>
      <SignInActions card={pending} />
    </>}
  </section>;
}

/** Waiting sign-in requests of a conversation, pinned above the transcript. Renders nothing when none wait. */
export function PendingCards({ conversationId, botName }: { conversationId: string | null; botName: string }) {
  const cards = usePendingCards(conversationId).filter((card) => card.tool === "request_sign_in" && !card.endedAt);
  if (!cards.length) return null;
  return <div className="crew-card-pinned" role="region" aria-label="Waiting for you">
    {cards.map((card) => <section key={card.id} className="crew-card" aria-label={`Sign in to ${str(card.args.site)}`}>
      <div className="crew-card-head"><LogIn size={14} aria-hidden /><h2>{botName} needs you to sign in to {str(card.args.site) || "a site"}</h2></div>
      <SignInActions card={card} compact />
    </section>)}
  </div>;
}

/** The display name of a connector id from the directory, or the text the bot gave. */
export function connectorLabel(id: string): string {
  if (id === "github") return "GitHub";
  if (id === "slack") return "Slack";
  return connectorDirectory.find((entry) => entry.id === id || entry.name.toLowerCase() === id.toLowerCase())?.name ?? id;
}

/** A bot suggests connecting an app so it can work with it directly. */
export function ConnectorCard({ tool, botName, dismissed, dismiss }: ToolCardProps & { dismissed: boolean; dismiss(): void }) {
  const { busy, problem, run } = useAction();
  if (dismissed || tool.error) return null;
  const app = connectorLabel(str(tool.args.connector));
  return <section className="crew-card" aria-label={`Connect ${app}`}>
    <div className="crew-card-head"><Plug size={14} aria-hidden /><h2>Connect {app} so {botName} can work with it directly</h2></div>
    {str(tool.args.why) && <p className="crew-card-body">{str(tool.args.why)}</p>}
    <div className="crew-card-actions">
      <span className="flex-1" />
      <button type="button" className="button" onClick={dismiss}>Not now</button>
      <button type="button" className="button primary" disabled={busy} onClick={() => void run(() => cardsApi.openConnectors())}>Connect</button>
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}

/** A short notice from the bot, dismissable. */
export function NoticeCard({ title, body, dismissed, dismiss }: { title: string; body: string; dismissed: boolean; dismiss(): void }) {
  if (dismissed) return null;
  return <section className="crew-card" aria-label="Notice">
    <div className="crew-card-head"><h2>{title}</h2>
      <button type="button" className="icon-button ml-auto" aria-label="Dismiss" title="Dismiss" onClick={dismiss}><X size={14} /></button></div>
    <p className="crew-card-body">{body}</p>
  </section>;
}

/** A bot changed its own setup (a skill, its profile, its model): what changed, with Undo when the change can be undone. */
export function AppliedChangeCard({ botName, summary, details, undo, undone: wasUndone = false }: {
  botName: string; summary: string; details?: string; undo?(): Promise<void>;
  /** The change was already undone (kept across restarts). */
  undone?: boolean;
}) {
  const { busy, problem, run } = useAction();
  const [undone, setUndone] = useState(wasUndone);
  useEffect(() => { if (wasUndone) setUndone(true); }, [wasUndone]);
  return <section className="crew-card" aria-label="Change made">
    <p className="crew-card-body">{botName} {summary}</p>
    {details && <details className="crew-card-details"><summary>Details</summary><pre className="crew-card-args">{details}</pre></details>}
    {undone ? <p className="crew-card-result">Undone</p> : undo && <div className="crew-card-actions"><span className="flex-1" />
      <button type="button" className="button" disabled={busy} onClick={() => void run(async () => { await undo(); setUndone(true); })}>Undo</button></div>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}

const FIELD_LABELS: Record<string, string> = { role: "Role", personality: "Standing instructions" };

/** The Details text of a profile change: each field before and after. */
export function profileChangeDetails(change: Pick<ProfileChange, "before" | "after">): string {
  return Object.keys(change.after).map((field) => {
    const before = change.before[field as keyof ProfileChange["before"]] || "(empty)";
    const after = change.after[field as keyof ProfileChange["after"]] || "(empty)";
    return `${FIELD_LABELS[field] ?? field}\nBefore: ${before}\nAfter: ${after}`;
  }).join("\n\n");
}

/** A bot changed its own role or standing instructions (`update_my_profile`): what changed, with Undo that survives a restart. */
export function ProfileChangeCard({ tool, botName, nameOf }: { tool: ToolView; botName: string; /** The name of the bot that made the change. */ nameOf?(botId: string): string | undefined }) {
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
  return <AppliedChangeCard botName={(change && nameOf?.(change.botId)) || botName} summary="updated its profile" undone={change?.undone ?? false}
    details={change ? profileChangeDetails(change) : undefined}
    undo={change ? async () => { setChange(await cardsApi.undoProfileChange(change.id)); } : undefined} />;
}
