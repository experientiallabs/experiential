import { useState, type ReactNode } from "react";
import { GitFork, LoaderCircle, Pin } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { BotAvatar } from "../Avatar.js";
import { useModelName } from "../../components/ModelPicker.js";
import { creditsLabel } from "../../components/TurnView.js";
import { MessageActions, Reactions } from "./MessageActions.js";
import type { MenuEntry } from "./Menu.js";
import { BranchNav, MenuAtPointer } from "./UserMessage.js";
import { timeLabel, type ReplySegment } from "./message-model.js";
import { useT } from "../locales/use-locale.js";

/** The bot's side of one run: who answered, its work, its reply (split where the user steered), and how it ended. */
export function BotMessage({ runId, speaker, ts, model, running, segments, raw, activity, cards, footer, ending, markdown, cost, pinned, reactions, forks, versions,
  copy, reply, react, menu, openFork }: {
  runId: string;
  speaker: CrewBot | undefined;
  ts: number | null;
  model: string;
  running: boolean;
  segments: ReplySegment[];
  /** Show the reply's Markdown source instead of rendering it. */
  raw: boolean;
  activity: ReactNode;
  cards: ReactNode;
  /** Feature rows under the reply's text (read aloud, media): the `messageFooters` slot. */
  footer?: ReactNode;
  ending: ReactNode;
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
  const modelName = useModelName();
  const [menuAt, setMenuAt] = useState<{ x: number; y: number } | null>(null);
  const hasText = segments.some((segment) => segment.kind === "text");
  const lastText = segments.findLastIndex((segment) => segment.kind === "text");
  return <div className="crew-msg crew-msg-bot crew-msg-in" data-message={`${runId}:bot`}
    onContextMenu={(event) => {
      if (window.getSelection()?.toString() || (event.target as HTMLElement).closest("a, button, input, textarea")) return;
      event.preventDefault();
      setMenuAt({ x: event.clientX, y: event.clientY });
    }}>
    {speaker ? <BotAvatar bot={speaker} size={32} state={running ? "working" : undefined} /> : <span className="w-8 flex-none" />}
    <div className="crew-msg-bot-body">
      <div className="crew-msg-head">
        <strong>{speaker?.name ?? t("crew.thread.bot")}</strong>
        {ts !== null && <span>{timeLabel(ts)}</span>}
        {model && <span title={model}>{modelName(model)}</span>}
        {running && <LoaderCircle size={12} className="animate-spin text-muted" aria-label={t("crew.thread.workingLabel")} />}
        {pinned && <Pin size={12} className="crew-pin-mark" aria-label={t("chatui.message.pinned")} />}
      </div>
      {activity}
      {cards}
      {segments.map((segment, index) => segment.kind === "steer"
        ? <div key={`steer-${index}`} className="crew-steered"><div className="crew-bubble">{segment.text}</div><p className="crew-bubble-note">{t("chatui.message.sentMidTurn")}</p></div>
        : <div key={`text-${index}`}>{raw ? <pre className="crew-raw">{segment.text}</pre> : markdown(segment.text, running && index === lastText)}</div>)}
      {footer}
      {ending}
      <Reactions reactions={reactions} toggle={react} />
      {forks.length > 0 && <div className="crew-forks">{forks.map((fork) => <button key={fork.conversationId} type="button" onClick={() => openFork(fork)}>
        <GitFork size={12} className="mr-1 inline" aria-hidden="true" />{t("chatui.message.openFork", { title: fork.title })}</button>)}</div>}
      {!running && (hasText || cost > 0 || versions) && <div className="crew-msg-meta">
        {versions && <BranchNav {...versions} />}
        {cost > 0 && <span title={`$${cost.toFixed(4)}`}>{creditsLabel(cost)}</span>}
        {hasText && <MessageActions copy={copy} reply={reply} react={react} menu={menu} />}
      </div>}
    </div>
    {menuAt && <MenuAtPointer at={menuAt} entries={menu} close={() => setMenuAt(null)} />}
  </div>;
}
