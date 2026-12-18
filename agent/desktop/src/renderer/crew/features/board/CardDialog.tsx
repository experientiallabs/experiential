import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { X } from "lucide-react";
import type { CrewRoster } from "../../../../shared.js";
import { BOARD_LIMITS, BOARD_STATUSES, canMove, type BoardActor, type BoardCard, type BoardStatus } from "../../../../main/crew-features/board-model.js";
import { t as translate, useT } from "../../locales/use-locale.js";
import { boardApi, problemText, statusLabel } from "./state.js";

const when = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
export const actorName = (roster: CrewRoster, actor: BoardActor) =>
  actor.kind === "user" ? translate("teams.memory.you") : actor.kind === "app" ? "Crew" : roster.bots.find((bot) => bot.id === actor.id)?.name ?? translate("teams.board.removedBot");

const pad = (value: number) => String(value).padStart(2, "0");
/** A time as the value of a date input (local day), and back. */
export const dateInput = (at: number | null) => { if (at === null) return ""; const date = new Date(at); return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`; };
export const fromDateInput = (value: string) => { if (!value) return null; const [year, month, day] = value.split("-").map(Number); return new Date(year!, month! - 1, day!).getTime(); };
const dateTimeInput = (at: number | null) => { if (at === null) return ""; const date = new Date(at); return `${dateInput(at)}T${pad(date.getHours())}:${pad(date.getMinutes())}`; };
const fromDateTimeInput = (value: string) => value ? new Date(value).getTime() : null;

/** Due date and approval, shared by the new-card and card dialogs. */
function PlanFields({ due, review, set }: { due: string; review: boolean; set: (change: { due?: string; review?: boolean }) => void }) {
  const t = useT();
  return <div className="board-field-pair">
    <label className="crew-field">{t("teams.board.dueLabel")}<input type="date" value={due} onChange={(event) => set({ due: event.target.value })} /></label>
    <label className="board-check"><input type="checkbox" checked={review} onChange={(event) => set({ review: event.target.checked })} />{t("teams.board.askApprove")}</label>
  </div>;
}

/** The owner and channel pickers, shared by the new-card and card dialogs. */
function OwnerFields({ roster, ownerId, channelId, set }: { roster: CrewRoster; ownerId: string; channelId: string; set: (change: { ownerId?: string; channelId?: string }) => void }) {
  const t = useT();
  return <div className="board-field-pair">
    <label className="crew-field">{t("teams.board.owner")}
      <select value={ownerId} onChange={(event) => set({ ownerId: event.target.value })}>
        <option value="">{t("teams.board.nobody")}</option>
        {roster.bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}</option>)}
      </select>
    </label>
    <label className="crew-field">{t("crew.app.channel")}
      <select value={channelId} onChange={(event) => set({ channelId: event.target.value })}>
        <option value="">{t("teams.board.none")}</option>
        {roster.channels.map((channel) => <option key={channel.id} value={channel.id}>{channel.name}</option>)}
      </select>
    </label>
  </div>;
}

function Dialog({ label, title, close, onSubmit, footer, children }: { label: string; title: ReactNode; close: () => void; onSubmit: () => Promise<void>; footer: ReactNode; children: ReactNode }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} className="crew-dialog board-dialog" aria-label={label} onClose={close}>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); void onSubmit(); }}>
      <header>{title}<button type="button" className="icon-button ms-auto" aria-label={t("crew.editor.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      {children}
      <footer>{footer}</footer>
    </form>
  </dialog>;
}

/** "New card": title, detail, owner and channel. */
export function NewCardDialog({ roster, preset, close }: { roster: CrewRoster; preset: { ownerId?: string; channelId?: string; status?: BoardStatus }; close: () => void }) {
  const t = useT();
  const [draft, setDraft] = useState({ title: "", detail: "", ownerId: preset.ownerId ?? "", channelId: preset.channelId ?? "", due: "", review: true });
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (change: Partial<typeof draft>) => setDraft((current) => ({ ...current, ...change }));
  return <Dialog label={t("teams.board.newCard")} title={<h2>{t("teams.board.newCard")}</h2>} close={close} onSubmit={async () => {
    setBusy(true); setProblem("");
    try { await boardApi.create({ title: draft.title, detail: draft.detail, ownerId: draft.ownerId || null, channelId: draft.channelId || null, status: preset.status ?? "todo", dueAt: fromDateInput(draft.due), review: draft.review }); close(); }
    catch (error) { setProblem(problemText(error)); } finally { setBusy(false); }
  }} footer={<>
    <button type="button" className="button" onClick={close}>{t("common.cancel")}</button>
    <button type="submit" className="button primary" disabled={busy || !draft.title.trim()}>{t("teams.board.addCard")}</button>
  </>}>
    <div className="crew-fields">
      <label className="crew-field">{t("teams.board.cardTitle")}<input value={draft.title} maxLength={BOARD_LIMITS.title} required autoFocus onChange={(event) => set({ title: event.target.value })} placeholder={t("teams.board.titlePlaceholder")} /></label>
      <label className="crew-field">{t("teams.memory.detail")}<textarea value={draft.detail} maxLength={BOARD_LIMITS.detail} onChange={(event) => set({ detail: event.target.value })} /></label>
      <OwnerFields roster={roster} ownerId={draft.ownerId} channelId={draft.channelId} set={set} />
      <PlanFields due={draft.due} review={draft.review} set={set} />
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    </div>
  </Dialog>;
}

/** One card: edit it, act on it (work, retry, review), read and add comments, see its moves, delete it. */
export function CardDialog({ card, roster, close }: { card: BoardCard; roster: CrewRoster; close: () => void }) {
  const t = useT();
  const initial = { title: card.title, detail: card.detail, ownerId: card.ownerId ?? "", channelId: card.channelId ?? "", due: dateInput(card.dueAt), review: card.review, back: dateTimeInput(card.laterUntil) };
  const [draft, setDraft] = useState(initial);
  const [comment, setComment] = useState("");
  const [problem, setProblem] = useState("");
  const [confirming, setConfirming] = useState(false);
  const cancelDelete = useRef<HTMLButtonElement>(null);
  useEffect(() => { if (confirming) cancelDelete.current?.focus(); }, [confirming]);
  const owner = roster.bots.find((bot) => bot.id === card.ownerId);
  const set = (change: Partial<typeof draft>) => setDraft((current) => ({ ...current, ...change }));
  const changed = (Object.keys(initial) as (keyof typeof initial)[]).some((key) => draft[key] !== initial[key]);
  async function act(action: () => Promise<unknown>, done = false) {
    setProblem("");
    try { await action(); if (done) close(); } catch (error) { setProblem(problemText(error)); }
  }
  const save = () => boardApi.update(card.id, { title: draft.title, detail: draft.detail, ownerId: draft.ownerId || null, channelId: draft.channelId || null,
    dueAt: fromDateInput(draft.due), review: draft.review, ...(card.status === "later" ? { laterUntil: fromDateTimeInput(draft.back) } : {}) });
  const sendComment = async () => { if (comment.trim()) { await boardApi.comment(card.id, comment); setComment(""); } };
  const working = !!card.run;
  const canWork = !!owner && !working && !changed && card.ownerId === (draft.ownerId || null);

  const actions = <div className="board-actions">
    {card.status === "review" && !working && <>
      <button type="button" className="button" onClick={() => void act(() => boardApi.move(card.id, "done"), true)}>{t("teams.board.approve")}</button>
      {owner && <button type="button" className="button" disabled={!comment.trim()} title={t("teams.board.requestHint")}
        onClick={() => void act(async () => { await sendComment(); await boardApi.work(card.id); }, true)}>{t("teams.board.requestChanges")}</button>}
    </>}
    {card.status !== "review" && card.status !== "done" && owner && <button type="button" className="button" disabled={!canWork} onClick={() => void act(() => boardApi.work(card.id), true)}>
      {working ? t("teams.board.isWorking", { name: owner.name }) : t("teams.board.askWork", { name: owner.name })}</button>}
    <label className="board-column-pick">
      <span className="sr-only">{t("teams.board.column")}</span>
      <select aria-label={t("teams.board.column")} value={card.status} onChange={(event) => void act(() => boardApi.move(card.id, event.target.value as BoardStatus))}>
        {BOARD_STATUSES.filter((status) => canMove(card.status, status)).map((status) => <option key={status} value={status}>{statusLabel(status)}</option>)}
      </select>
    </label>
  </div>;

  return <Dialog label={t("teams.board.card")} title={<h2 className="truncate">{card.title}</h2>} close={close} onSubmit={() => act(save)} footer={confirming
    ? <><span className="me-auto text-[13px]">{t("teams.board.deleteConfirm")}</span>
      <button ref={cancelDelete} type="button" className="button" onClick={() => setConfirming(false)}>{t("common.cancel")}</button>
      <button type="button" className="button board-danger" onClick={() => void act(() => boardApi.remove(card.id), true)}>{t("teams.dept.menu.delete")}</button></>
    : <><button type="button" className="board-text-danger me-auto" onClick={() => setConfirming(true)}>{t("teams.board.deleteCard")}</button>
      <button type="button" className="button" onClick={close}>{t("crew.editor.close")}</button>
      <button type="submit" className="button primary" disabled={!changed || !draft.title.trim()}>{t("common.save")}</button></>}>
    <div className="crew-fields">
      {actions}
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      <label className="crew-field">{t("teams.board.cardTitle")}<input value={draft.title} maxLength={BOARD_LIMITS.title} required onChange={(event) => set({ title: event.target.value })} /></label>
      <label className="crew-field">{t("teams.memory.detail")}<textarea value={draft.detail} maxLength={BOARD_LIMITS.detail} onChange={(event) => set({ detail: event.target.value })} /></label>
      <OwnerFields roster={roster} ownerId={draft.ownerId} channelId={draft.channelId} set={set} />
      <PlanFields due={draft.due} review={draft.review} set={set} />
      {card.status === "later" && <label className="crew-field">{t("teams.board.bringBack")}<input type="datetime-local" value={draft.back} onChange={(event) => set({ back: event.target.value })} /></label>}
      {card.result && <section aria-label={t("teams.board.result")} className="board-block">
        <h3>{t("teams.board.result")}</h3>
        {card.resultBy && card.resultAt && <span className="board-log-meta"><strong>{actorName(roster, card.resultBy)}</strong> {when.format(card.resultAt)}</span>}
        <p className="whitespace-pre-wrap">{card.result}</p>
        {card.versions.length > 0 && <details className="board-versions"><summary>{t("teams.board.earlier", { count: card.versions.length })}</summary>
          <ol className="board-log">{[...card.versions].reverse().map((version, index) => <li key={index}>
            <span className="board-log-meta"><strong>{actorName(roster, version.by)}</strong> {when.format(version.at)}</span>
            <span className="whitespace-pre-wrap">{version.text}</span></li>)}</ol></details>}
      </section>}
      <section aria-label={t("teams.board.comments")} className="board-block">
        <h3>{t("teams.board.comments")}</h3>
        {card.comments.length > 0 && <ol className="board-log">{card.comments.map((entry) => <li key={entry.id}>
          <span className="board-log-meta"><strong>{actorName(roster, entry.by)}</strong> {when.format(entry.at)}</span>
          <span className="whitespace-pre-wrap">{entry.text}</span></li>)}</ol>}
        <div className="board-comment">
          <input aria-label={t("teams.board.comment")} value={comment} maxLength={BOARD_LIMITS.comment} placeholder={t("teams.board.addComment")}
            onChange={(event) => setComment(event.target.value)}
            onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); void act(sendComment); } }} />
          <button type="button" className="button" disabled={!comment.trim()} onClick={() => void act(sendComment)}>{t("teams.board.comment")}</button>
        </div>
      </section>
      <section aria-label={t("teams.board.history")} className="board-block">
        <h3>{t("teams.board.history")}</h3>
        <ol className="board-log">{[...card.history].reverse().map((move, index) => <li key={index} className="board-log-move">
          <span>{move.from ? t("teams.board.movedFrom", { name: actorName(roster, move.by), from: statusLabel(move.from), to: statusLabel(move.to) }) : t("teams.board.addedTo", { name: actorName(roster, move.by), to: statusLabel(move.to) })}</span>
          <span className="board-log-meta">{when.format(move.at)}</span></li>)}</ol>
      </section>
    </div>
  </Dialog>;
}
