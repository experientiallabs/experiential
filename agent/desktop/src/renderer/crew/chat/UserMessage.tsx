import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, FileText, Pin, Quote } from "lucide-react";
import { MessageActions, Reactions } from "./MessageActions.js";
import { Button, Menu, type MenuEntry } from "../../ui/index.js";
import { attachmentName, citationsOf, fullTime, isLong, quoteOf, timeLabel } from "./message-model.js";
import { useT } from "../locales/use-locale.js";
import { withMentions } from "../composer/mentions.js";
import { withThreadRefs } from "../composer/thread-refs.js";
import { useMediaUrl } from "../features/voice/media-store.js";
import { useCrewView } from "../view.js";

const PICTURE = /\.(png|jpe?g|gif|webp)$/i;

/** A picture the person attached, as a thumbnail that opens it. */
function PictureThumb({ path, open }: { path: string; open(): void }) {
  const t = useT();
  const { conversationId } = useCrewView();
  const { url } = useMediaUrl(conversationId, path);
  return <button type="button" className="crew-user-picture" title={path} aria-label={t("chatActions.openPicture", { name: attachmentName(path) })} onClick={open}>
    {url ? <img src={url} alt="" /> : <FileText size={14} aria-hidden="true" />}
  </button>;
}

/** "Previous version" / "Next version" with the index, under a message that has several versions. */
export function BranchNav({ index, count, go, busy }: { index: number; count: number; go(index: number): void; busy: boolean }) {
  const t = useT();
  if (count < 2) return null;
  return <span className="crew-branch-nav" role="group" aria-label={t("chatui.versions.label")}>
    <button type="button" aria-label={t("chatui.versions.previous")} disabled={busy || index === 0} onClick={() => go(index - 1)}><ChevronLeft size={14} /></button>
    <span aria-live="polite">{index + 1}/{count}</span>
    <button type="button" aria-label={t("chatui.versions.next")} disabled={busy || index === count - 1} onClick={() => go(index + 1)}><ChevronRight size={14} /></button>
  </span>;
}

/** Edits a sent message in place: the send key resubmits, Escape cancels. */
function BubbleEditor({ initial, save, cancel }: { initial: string; save(text: string): void; cancel(): void }) {
  const t = useT();
  const [text, setText] = useState(initial);
  const field = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const element = field.current;
    if (!element) return;
    element.focus();
    element.setSelectionRange(element.value.length, element.value.length);
    element.style.height = `${Math.min(element.scrollHeight, 320)}px`;
  }, []);
  return <div className="crew-bubble-editor">
    <textarea ref={field} aria-label={t("chatui.message.edit")} value={text} onChange={(event) => { setText(event.target.value); event.target.style.height = `${Math.min(event.target.scrollHeight, 320)}px`; }}
      onKeyDown={(event) => {
        if (event.key === "Escape") { event.preventDefault(); cancel(); }
        else if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); if (text.trim()) save(text); }
      }} />
    <div className="mt-2 flex justify-end gap-2">
      <Button size="sm" onClick={cancel}>{t("common.cancel")}</Button>
      <Button size="sm" variant="primary" disabled={!text.trim() || text === initial} onClick={() => save(text)}>{t("chatui.message.send")}</Button>
    </div>
  </div>;
}

/** The user's message of one run: bubble, attachments, versions, reactions and actions. */
export function UserMessage({ runId, text, parts, attachments, ts, pinned, reactions, versions, editing, setEditing, edit, copy, menu, react, openFile, steeredNote, openQuote, mentions = null }: {
  runId: string;
  text: string;
  /** Queued messages that started together as this turn: each is its own bubble, in the order sent. */
  parts?: string[];
  attachments: string[];
  ts: number | null;
  pinned: boolean;
  reactions: string[];
  versions: { index: number; count: number; go(index: number): void; busy: boolean } | null;
  editing: boolean;
  setEditing(editing: boolean): void;
  edit(text: string): void;
  copy(): Promise<void>;
  menu: MenuEntry[];
  react(reaction: string): void;
  openFile(path: string): void;
  steeredNote?: string;
  /** Jumps to where a quoted passage came from. */
  openQuote?(quote: string): void;
  /** The chat's mentions ("@Nova"), drawn as the message box draws them. */
  mentions?: RegExp | null;
}) {
  const t = useT();
  const [expanded, setExpanded] = useState(false);
  const [menuAt, setMenuAt] = useState<{ x: number; y: number } | null>(null);
  const bubbles = parts && parts.length > 1 ? parts : [text];
  const long = bubbles.some((part) => isLong(quoteOf(citationsOf(part).body).body));
  return <div className="crew-msg crew-msg-user crew-msg-in" data-message={`${runId}:user`} aria-label={t("chatui.message.yours")}
    onContextMenu={(event) => {
      if (editing || window.getSelection()?.toString() || (event.target as HTMLElement).closest("a, button, textarea")) return;
      event.preventDefault();
      setMenuAt({ x: event.clientX, y: event.clientY });
    }}>
    {attachments.length > 0 && <div className="mb-2 flex max-w-[80%] flex-wrap justify-end gap-2" aria-label={t("chatui.message.attachments", { count: attachments.length })}>
      {/* Pictures as a small gallery first, other files as chips after them. */}
      {attachments.filter((path) => PICTURE.test(path)).map((path) => <PictureThumb key={path} path={path} open={() => openFile(path)} />)}
      {attachments.filter((path) => !PICTURE.test(path)).map((path) => <button key={path} type="button" className="crew-file-chip" title={path} onClick={() => openFile(path)}>
        <FileText size={14} aria-hidden="true" /><span className="truncate">{attachmentName(path)}</span>
      </button>)}
    </div>}
    {editing ? <BubbleEditor initial={text} cancel={() => setEditing(false)} save={(next) => { setEditing(false); edit(next); }} />
      : text && <div className="crew-bubbles">{bubbles.map((part, index) => {
        const cited = citationsOf(part);
        const { quote, body } = quoteOf(cited.body);
        return <div key={index} className="crew-bubble" data-clipped={isLong(body) && !expanded ? "" : undefined}>

          {quote && (openQuote ? <button type="button" className="crew-quote" title={t("chatui.message.goToSource")} onClick={() => openQuote(quote)}>{quote}</button>
            : <span className="crew-quote" title={quote}>{quote}</span>)}
          {withThreadRefs(body, (part) => withMentions(part, mentions))}
          {cited.citations.length > 0 && <span className="crew-citations crew-citations-below" role="list" aria-label={t("chatActions.citations")}>
            {cited.citations.map((citation, at) => <button key={at} type="button" role="listitem" className="crew-citation-chip"
              title={`${citation.quote}${citation.comment ? `\n${citation.comment}` : ""}`} aria-label={t("chatActions.citationGo", { quote: citation.quote.slice(0, 60) })}
              onClick={() => openQuote ? openQuote(citation.quote) : undefined}>
              <Quote size={12} aria-hidden="true" className="flex-none" /><span className="truncate">{citation.quote}</span>
            </button>)}
          </span>}
        </div>;
      })}</div>}
    {!editing && long && <button type="button" className="mt-1 text-[12px] text-muted hover:text-ink" onClick={() => setExpanded(!expanded)}>{expanded ? t("chatui.message.showLess") : t("chatui.message.showFull")}</button>}
    {steeredNote && <p className="crew-bubble-note">{steeredNote}</p>}
    <Reactions reactions={reactions} toggle={react} />
    {!editing && <div className="crew-msg-meta">
      {pinned && <Pin size={12} className="crew-pin-mark" aria-label={t("chatui.message.pinned")} />}
      {versions && <BranchNav {...versions} />}
      {/* Your own message: copy and edit; reacting to yourself is noise, and the rest is on right click. */}
      <MessageActions copy={copy} {...menu.some((entry) => entry.id === "edit") ? { edit: () => setEditing(true) } : {}} />
      {ts !== null && <span title={fullTime(ts)}>{timeLabel(ts)}</span>}
    </div>}
    {menuAt && <MenuAtPointer at={menuAt} entries={menu} close={() => setMenuAt(null)} />}
  </div>;
}

export function MenuAtPointer({ at, entries, close }: { at: { x: number; y: number }; entries: MenuEntry[]; close(): void }) {
  const t = useT();
  return <Menu label={t("chatui.actions.label")} anchor={at} entries={entries} close={close} />;
}
