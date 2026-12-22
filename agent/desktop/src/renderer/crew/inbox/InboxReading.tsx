import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { ArrowUp, ChevronDown, ChevronLeft, ChevronUp, MoreHorizontal } from "lucide-react";
import type { CrewInboxItem } from "../../../shared.js";
import { ChatMenu } from "../ChatMenu.js";
import { useCrewView } from "../view.js";
import { itemWords, READ_AFTER_MS, answerText } from "./model.js";
import { InboxCaption, decide, message, openInChat, senderName } from "./parts.js";
import { ApprovalCard } from "../../ui/index.js";
import { ApprovalMark } from "../chat/cards/index.js";
import { inboxActions } from "./store.js";
import { useT } from "../locales/use-locale.js";

/** Marks an opened item read once it has been on screen this long with the window focused (N-258). */
function useReadAfter(item: CrewInboxItem, marked: () => void): void {
  const done = useRef(false);
  useEffect(() => {
    done.current = false;
    if (item.read || item.kind === "approval") return;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const arm = () => {
      if (timer || done.current || !document.hasFocus()) return;
      timer = setTimeout(() => { done.current = true; inboxActions.read(item.id, true); marked(); }, READ_AFTER_MS);
    };
    const disarm = () => { if (timer) clearTimeout(timer); timer = null; };
    arm();
    window.addEventListener("focus", arm);
    window.addEventListener("blur", disarm);
    return () => { disarm(); window.removeEventListener("focus", arm); window.removeEventListener("blur", disarm); };
    // Only a different item restarts the clock; `marked` is a fresh closure each render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [item.id]);
}

/** The answer box of a question: options as radio cards (keys 1-9), a note and Send (N-256). */
function QuestionAnswer({ item, settled }: { item: CrewInboxItem; settled: () => void }) {
  const t = useT();
  const [choice, setChoice] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const options = item.options ?? [];
  const text = answerText(choice, note);
  async function send() {
    if (!text || sending) return;
    setSending(true); setProblem(null);
    try {
      await window.desktop.crew.send(item.chat, text);
      inboxActions.done(item.id);
      settled();
    } catch (error) { setProblem(message(error)); }
    finally { setSending(false); }
  }
  function pick(event: KeyboardEvent<HTMLDivElement>) {
    if (event.target instanceof HTMLTextAreaElement || event.metaKey || event.ctrlKey || event.altKey) return;
    const index = Number(event.key) - 1;
    if (Number.isInteger(index) && index >= 0 && index < options.length) { event.preventDefault(); setChoice(options[index] ?? null); }
  }
  return <div className="crew-inbox-answer" onKeyDown={pick}>
    {options.length > 0 && <div role="radiogroup" aria-label={t("shellui.inbox.choices")} className="crew-inbox-options">
      {options.map((option, index) => <label key={option} className="crew-inbox-option" data-checked={choice === option ? "" : undefined}>
        <input type="radio" name={`inbox-${item.id}`} checked={choice === option} onChange={() => setChoice(option)} />
        <span className="crew-inbox-key" aria-hidden="true">{index + 1}</span>
        <span>{option}</span>
      </label>)}
    </div>}
    <div className="crew-inbox-note">
      <textarea aria-label={options.length ? t("shellui.inbox.addNote") : t("shellui.inbox.writeAnswer")} placeholder={options.length ? t("shellui.inbox.addNote") : t("shellui.inbox.writeAnswer")} rows={options.length ? 2 : 4}
        value={note} onChange={(event) => setNote(event.target.value)}
        onKeyDown={(event) => { if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); void send(); } }} />
      <button type="button" className="crew-inbox-send" aria-label={t("shellui.inbox.send")} disabled={!text || sending} onClick={() => void send()}><ArrowUp size={15} /></button>
    </div>
    {problem && <p role="alert" className="crew-inbox-problem">{problem}</p>}
  </div>;
}

/** One item, read in the panel: its caption, its text, and how to answer it (N-254, N-255). */
export function InboxReading({ item, index, total, back, go, settled }: {
  item: CrewInboxItem; index: number; total: number; back: () => void; go: (by: -1 | 1) => void; settled: () => void;
}) {
  const t = useT();
  const view = useCrewView();
  const words = itemWords(item);
  const [menu, setMenu] = useState<{ left: number; top: number; right: number; bottom: number } | null>(null);
  const [marked, setMarked] = useState(false);
  useEffect(() => setMarked(false), [item.id]);
  useReadAfter(item, () => setMarked(true));
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus(), [item.id]);
  const finish = () => { inboxActions.done(item.id); settled(); };
  return <div className="crew-inbox-reading">
    <div className="crew-inbox-readbar">
      <button type="button" className="crew-inbox-back" onClick={back}><ChevronLeft size={15} />{t("shellui.inbox.title")}</button>
      <span className="crew-inbox-position">{t("shellui.inbox.position", { index: index + 1, total })}</span>
      <button type="button" className="icon-button" aria-label={t("shellui.inbox.previous")} disabled={index <= 0} onClick={() => go(-1)}><ChevronUp size={15} /></button>
      <button type="button" className="icon-button" aria-label={t("shellui.inbox.next")} disabled={index >= total - 1} onClick={() => go(1)}><ChevronDown size={15} /></button>
      <button type="button" className="icon-button" aria-label={t("shellui.profile.more")} aria-haspopup="menu" onClick={(event) => {
        const box = event.currentTarget.getBoundingClientRect(); setMenu({ left: box.left, top: box.top, right: box.right, bottom: box.bottom });
      }}><MoreHorizontal size={15} /></button>
    </div>
    {menu && <ChatMenu label={t("shellui.inbox.itemActions")} at={menu} align="end" close={() => setMenu(null)} actions={[
      { id: "open", label: t("shellui.inbox.openInChat"), run: () => openInChat(view, item) },
      ...(item.kind === "approval" || item.done ? [] : [{ id: "done", label: t("shellui.common.done"), run: finish }]),
    ]} />}
    <div className="crew-inbox-readbody">
      <InboxCaption item={item} />
      {/* An approval's card carries the same title, so the heading is for screen readers and focus only (round 3 P-R12). */}
      {/* D-032: what the bot wrote in that turn just before asking (a routine's report), above the question. */}
      {item.kind === "asked" && item.context && <blockquote className="crew-inbox-context" aria-label={t("roster.inbox.context", { name: senderName(view, item) })}>{item.context}</blockquote>}
      <h3 ref={heading} tabIndex={-1} className={item.kind === "approval" ? "sr-only" : "crew-inbox-readhead"}>{words.headline}</h3>
      {words.text && words.text !== words.headline && item.kind !== "approval" && <p className="crew-inbox-text">{words.text}</p>}
      {words.details && <details className="crew-inbox-details"><summary>{t("chatui.handoff.details")}</summary><pre className="crew-inbox-args">{words.details}</pre></details>}
      {item.kind === "asked" && !item.done && <QuestionAnswer key={item.id} item={item} settled={settled} />}
      {item.kind === "approval" && <div className="crew-inbox-approval">
        <ApprovalCard title={item.headline} summary={senderName(view, item)} {...item.request ? { mark: <ApprovalMark request={item.request} /> } : {}} details={item.text ? <pre className="crew-inbox-args">{item.text}</pre> : undefined}
          onDecide={(decision) => { decide(view, item, decision); settled(); }} />
      </div>}
      {item.kind !== "asked" && item.kind !== "approval" && <div className="crew-inbox-buttons">
        <button type="button" className="button" onClick={() => openInChat(view, item)}>{t("shellui.inbox.openInChat")}</button>
        {!item.done && <button type="button" className="button" onClick={finish}>{t("shellui.common.done")}</button>}
      </div>}
    </div>
    {marked && <div className="crew-inbox-footer" role="status">
      {t("shellui.inbox.markedRead")} · <button type="button" className="ui-link" onClick={() => { inboxActions.read(item.id, false); setMarked(false); }}>{t("shellui.toast.undo")}</button>
    </div>}
  </div>;
}
