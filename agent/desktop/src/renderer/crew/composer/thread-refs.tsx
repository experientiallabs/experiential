import type { ReactNode } from "react";
import { MessageSquare } from "lucide-react";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";

/** A thread the message box can reference with "#": its title and the Crew link that opens it. */
export interface ThreadRef { id: string; title: string; link: string }

/** The link that opens a bot's conversation (the open-link path's own form). */
export const threadRefLink = (botId: string, conversationId: string) => `exp-crew://thread/${conversationId}?owner=${botId}`;

/** How a reference is written into a message: a Markdown link, so the bot reads the title and where it points. */
export function threadReference(ref: ThreadRef): string {
  return `[#${ref.title.replace(/[[\]\n]/g, " ").trim()}](${ref.link})`;
}

/** A reference in a message: `[#Title](exp-crew://thread/<conversation>?owner=<bot>)`. */
const REFERENCE = /\[#([^\]\n]{1,200})\]\((exp-crew:\/\/thread\/[0-9a-f-]{36}\?owner=[0-9a-f-]{36})\)/gi;

/** The conversation and owner a reference names; null when it is not a thread link. */
export function parseThreadLink(link: string): { conversationId: string; owner: string } | null {
  const match = /^exp-crew:\/\/thread\/([0-9a-f-]{36})\?owner=([0-9a-f-]{36})$/i.exec(link);
  return match ? { conversationId: match[1]!, owner: match[2]! } : null;
}

/** One reference as a sent message shows it: "Open #Title", which opens that thread. */
export function ThreadRefLink({ title, link }: { title: string; link: string }) {
  const t = useT();
  const view = useCrewView();
  const target = parseThreadLink(link);
  const bot = target ? view.roster.bots.find((entry) => entry.id === target.owner) : undefined;
  const gone = !bot || !bot.threads.includes(target!.conversationId);
  return <button type="button" className="crew-thread-ref" disabled={gone} title={gone ? t("chatui.threadRef.gone") : undefined}
    onClick={() => { if (!gone) view.select({ kind: "bot", id: bot.id, thread: target!.conversationId }); }}>
    <MessageSquare size={12} aria-hidden="true" />{t("chatui.threadRef.open", { title })}
  </button>;
}

/** Text with each thread reference drawn as its link; `rest` draws the text between (mentions). */
export function withThreadRefs(text: string, rest: (part: string) => ReactNode): ReactNode {
  // A global pattern's lastIndex carries into matchAll, so the check uses a fresh copy.
  if (!new RegExp(REFERENCE.source, "i").test(text)) return rest(text);
  const parts: ReactNode[] = [];
  let at = 0;
  for (const match of text.matchAll(REFERENCE)) {
    if (match.index > at) parts.push(<span key={`t${at}`}>{rest(text.slice(at, match.index))}</span>);
    parts.push(<ThreadRefLink key={`r${match.index}`} title={match[1]!} link={match[2]!} />);
    at = match.index + match[0].length;
  }
  if (at < text.length) parts.push(<span key={`t${at}`}>{rest(text.slice(at))}</span>);
  return parts;
}
