import { Fragment, useEffect, useRef, useState, type ReactNode } from "react";
import { GitFork, Pin } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { BotAvatar } from "../Avatar.js";
import { MessageActions, Reactions } from "./MessageActions.js";
import { Credits, ModelName, type MenuEntry } from "../../ui/index.js";
import { BranchNav, MenuAtPointer } from "./UserMessage.js";
import { fullTime, timeLabel, type ReplySegment } from "./message-model.js";
import { useT } from "../locales/use-locale.js";

/** The bot's side of one run: who answered, its work, its reply (split where the user steered), and how it ended. */
export function BotMessage({ head, runId, speaker, model, ts, running, segments, raw, activity, cards, footer, ending, turnActions, markdown, cost, pinned, reactions, forks, versions,
  copy, reply, react, menu, openFork }: {
  /** Features' marks in the header, beside the time. */
  head?: ReactNode;
  runId: string;
  speaker: CrewBot | undefined;
  /** The model that answered, when it is not the bot's own (a chat's own model, a backup). */
  model?: string;
  ts: number | null;
  running: boolean;
  segments: ReplySegment[];
  /** Show the reply's Markdown source instead of rendering it. */
  raw: boolean;
  activity: ReactNode;
  cards: ReactNode;
  /** Feature rows under the reply's text (read aloud, media): the `messageFooters` slot. */
  footer?: ReactNode;
  ending: ReactNode;
  /** Actions on the turn (Put files back, Redo this step): the first items of the one action row under the reply. */
  turnActions?: ReactNode;
  markdown(text: string, streaming: boolean): ReactNode;
  cost: number;
  pinned: boolean;
  reactions: string[];
  forks: { conversationId: string; title: string }[];
  versions: { index: number; count: number; go(index: number): void; busy: boolean } | null;
  copy(): Promise<void>;
  reply(): void;
  react(reaction: string): void;
  menu: MenuEntry[];
  openFork(fork: { conversationId: string; title: string }): void;
}) {
  const t = useT();
  const [menuAt, setMenuAt] = useState<{ x: number; y: number } | null>(null);
  // The moment the working line becomes the reply, the reply pops once (520 ms).
  const [pop, setPop] = useState(false);
  const wasRunning = useRef(running);
  useEffect(() => {
    if (wasRunning.current && !running) { setPop(true); const timer = setTimeout(() => setPop(false), 520); wasRunning.current = running; return () => clearTimeout(timer); }
    wasRunning.current = running;
    return undefined;
  }, [running]);
  const hasText = segments.some((segment) => segment.kind === "text");
  const lastText = segments.findLastIndex((segment) => segment.kind === "text");
  // Messages the user steered in before the bot wrote anything are the user's own rows, above the bot's
  // head, so the head never sits empty over them.
  const lead = segments.findIndex((segment) => segment.kind === "text");
  const leading = lead < 0 ? segments.length : lead;
  return <Fragment>
  {segments.slice(0, leading).map((segment, index) => <div key={`lead-${index}`} className="crew-msg crew-msg-user crew-msg-in">
    <div className="crew-bubble">{segment.text}</div><p className="crew-bubble-note">{t("chatui.message.sentMidTurn")}</p>
  </div>)}
  <div className="crew-msg crew-msg-bot crew-msg-in" data-message={`${runId}:bot`} data-pop={pop || undefined}
    onContextMenu={(event) => {
      if (window.getSelection()?.toString() || (event.target as HTMLElement).closest("a, button, input, textarea")) return;
      event.preventDefault();
      setMenuAt({ x: event.clientX, y: event.clientY });
    }}>
    {speaker ? <BotAvatar bot={speaker} size={32} state={running ? "working" : undefined} /> : <span className="w-8 flex-none" />}
    <div className="crew-msg-bot-body">
      <div className="crew-msg-head">
        <strong>{speaker?.name ?? t("crew.thread.bot")}</strong>
        {model && <span className="crew-msg-model" title={model}><ModelName id={model} /></span>}
        {ts !== null && <span title={fullTime(ts)}>{timeLabel(ts)}</span>}
        {/* What the reply cost shows beside its time on hover only; the sidebar keeps the running total. */}
        {!running && cost > 0 && <span className="crew-msg-cost"><Credits usd={cost} /></span>}
        {pinned && <Pin size={12} className="crew-pin-mark" aria-label={t("chatui.message.pinned")} />}
        {head}
      </div>
      {activity}
      {cards}
      {segments.map((segment, index) => index < leading ? null : segment.kind === "steer"
        ? <div key={`steer-${index}`} className="crew-steered"><div className="crew-bubble">{segment.text}</div><p className="crew-bubble-note">{t("chatui.message.sentMidTurn")}</p></div>
        : <div key={`text-${index}`}>{raw ? <pre className="crew-raw">{segment.text}</pre> : markdown(segment.text, running && index === lastText)}</div>)}
      {footer}
      {ending}
      <Reactions reactions={reactions} toggle={react} />
      {forks.length > 0 && <div className="crew-forks">{forks.map((fork) => <button key={fork.conversationId} type="button" onClick={() => openFork(fork)}>
        <GitFork size={12} className="me-1 inline" aria-hidden="true" />{t("chatui.message.openFork", { title: fork.title })}</button>)}</div>}
      {/* One action row: the turn's own actions, the version switch, then reply, copy, react and more on hover. */}
      {!running && (hasText || versions || turnActions) && <div className="crew-msg-meta">
        {turnActions}
        {versions && <BranchNav {...versions} />}
        {hasText && <MessageActions copy={copy} reply={reply} react={react} menu={menu} />}
      </div>}
    </div>
    {menuAt && <MenuAtPointer at={menuAt} entries={menu} close={() => setMenuAt(null)} />}
  </div>
  </Fragment>;
}
