import { useEffect, useId, useRef, useState } from "react";
import type { CrewRoster } from "../../../../shared.js";
import { BOARD_LIMITS, BOARD_STATUSES, canMove, holdOf, waitsFor, type BoardActor, type BoardCard, type BoardStatus } from "../../../../main/crew-features/board-model.js";
import { X } from "lucide-react";
import { Markdown } from "../../../components/Markdown.js";
import { Button, Checkbox, DateTimeField, Dialog, IconButton, Select } from "../../../ui/index.js";
import { t as translate, useT } from "../../locales/use-locale.js";
import { boardApi, closeBoard, problemText, statusLabel } from "./state.js";
import type { FilesApi } from "../../../../main/crew-features/files-types.js";
import { crewFeature } from "../../view.js";
import { filesPage } from "../files/state.js";

const files = crewFeature<FilesApi>("files");

/** A file of the team folder delivered as the card's result: open it on the Files page, change or remove it. */
function TeamFileResult({ card, act }: { card: BoardCard; act: (action: () => Promise<unknown>) => Promise<void> }) {
  const t = useT();
  const id = useId();
  const [paths, setPaths] = useState<string[] | null>(null);
  useEffect(() => { void files.list("team").then((listing) => setPaths(listing.files.map((file) => file.path)), () => setPaths([])); }, []);
  const name = card.resultFile?.split("/").at(-1) ?? "";
  return <div className="crew-field"><label htmlFor={`${id}-file`}>{t("teams.board.resultFile")}</label>
    {card.resultFile && <div className="board-result-file">
      <button type="button" className="board-link" title={card.resultFile} onClick={() => { closeBoard(); filesPage.open("team", card.resultFile); }}>{t("teams.board.openResultFile", { name })}</button>
      <IconButton size={24} label={t("teams.board.removeResultFile", { name })} icon={<X size={12} />} onClick={() => void act(() => boardApi.update(card.id, { resultFile: null }))} />
    </div>}
    <Select id={`${id}-file`} label={t("teams.board.resultFile")} value="" disabled={!paths?.length}
      onChange={(value) => { if (value) void act(() => boardApi.update(card.id, { resultFile: value })); }}
      options={[{ value: "", label: paths && !paths.length ? t("teams.board.noTeamFiles") : t("teams.board.chooseTeamFile") }, ...(paths ?? []).map((path) => ({ value: path, label: path }))]} />
  </div>;
}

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
  const id = useId();
  return <div className="board-field-pair">
    <div className="crew-field"><label htmlFor={`${id}-due`}>{t("teams.board.dueLabel")}</label>
      <DateTimeField id={`${id}-due`} mode="date" clearable label={t("teams.board.dueLabel")} value={due} onChange={(next) => set({ due: next })} /></div>
    <Checkbox className="board-check" checked={review} onChange={(event) => set({ review: event.target.checked })} label={t("teams.board.askApprove")} />
  </div>;
}

/** The owner and channel pickers, shared by the new-card and card dialogs. */
function OwnerFields({ roster, ownerId, channelId, set }: { roster: CrewRoster; ownerId: string; channelId: string; set: (change: { ownerId?: string; channelId?: string }) => void }) {
  const t = useT();
  const id = useId();
  return <div className="board-field-pair">
    <div className="crew-field"><label htmlFor={`${id}-owner`}>{t("teams.board.owner")}</label>
      <Select id={`${id}-owner`} label={t("teams.board.owner")} value={ownerId} onChange={(value) => set({ ownerId: value })}
        options={[{ value: "", label: t("teams.board.nobody") }, ...roster.bots.map((bot) => ({ value: bot.id, label: bot.name }))]} />
    </div>
    <div className="crew-field"><label htmlFor={`${id}-channel`}>{t("crew.app.channel")}</label>
      <Select id={`${id}-channel`} label={t("crew.app.channel")} value={channelId} onChange={(value) => set({ channelId: value })}
        options={[{ value: "", label: t("knowledge.board.noChannel") }, ...roster.channels.map((channel) => ({ value: channel.id, label: `#${channel.name}` }))]} />
    </div>
  </div>;
}

const splitLabels = (value: string) => value.split(",").map((label) => label.trim()).filter(Boolean);

/**
 * What a card waits for (cards that must be done first) and its labels. A card already waiting,
 * directly or not, for this one is left out of the choices: that would be a loop.
 */
function WaitFields({ card, cards, needs, labels, set }: { card: BoardCard | null; cards: readonly BoardCard[]; needs: string; labels: string; set: (change: { needs?: string; labels?: string }) => void }) {
  const t = useT();
  const id = useId();
  const chosen = needs ? needs.split(",") : [];
  const board = { version: 1 as const, cards: [...cards] };
  const choices = cards.filter((entry) => entry.id !== card?.id && !chosen.includes(entry.id) && !(card && waitsFor(board, entry.id, card.id)));
  return <>
    <div className="crew-field"><span id={`${id}-wait`}>{t("teams.board.waitFor")}</span>
      {chosen.length > 0 && <ul className="board-needs" aria-labelledby={`${id}-wait`}>{chosen.map((need) => {
        const target = cards.find((entry) => entry.id === need);
        return <li key={need} className="board-label">
          <span className="truncate">{target?.title ?? t("teams.board.removedCard")}{target ? ` · ${statusLabel(target.status)}` : ""}</span>
          <IconButton size={24} label={t("teams.board.stopWaiting", { title: target?.title ?? "" })} icon={<X size={12} />} onClick={() => set({ needs: chosen.filter((entry) => entry !== need).join(",") })} />
        </li>;
      })}</ul>}
      {chosen.length < BOARD_LIMITS.needs && choices.length > 0 && <Select label={t("teams.board.addWait")} value="" onChange={(value) => { if (value) set({ needs: [...chosen, value].join(",") }); }}
        options={[{ value: "", label: t("teams.board.addWait") }, ...choices.map((entry) => ({ value: entry.id, label: entry.title }))]} />}
    </div>
    <label className="crew-field">{t("teams.board.labels")}<input value={labels} placeholder={t("teams.board.labelsHint")} onChange={(event) => set({ labels: event.target.value })} /></label>
  </>;
}

/** "New card": title, detail, owner and channel. */
export function NewCardDialog({ roster, cards, preset, close }: { roster: CrewRoster; cards: readonly BoardCard[]; preset: { ownerId?: string; channelId?: string; status?: BoardStatus }; close: () => void }) {
  const t = useT();
  const [draft, setDraft] = useState({ title: "", detail: "", ownerId: preset.ownerId ?? "", channelId: preset.channelId ?? "", due: "", review: true, needs: "", labels: "" });
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (change: Partial<typeof draft>) => setDraft((current) => ({ ...current, ...change }));
  const dirty = !!(draft.title.trim() || draft.detail.trim());
  return <Dialog title={t("teams.board.newCard")} onClose={close} dirty={dirty} onSubmit={() => void (async () => {
    setBusy(true); setProblem("");
    try { await boardApi.create({ title: draft.title, detail: draft.detail, ownerId: draft.ownerId || null, channelId: draft.channelId || null, status: preset.status ?? "todo", dueAt: fromDateInput(draft.due), review: draft.review,
      needs: draft.needs ? draft.needs.split(",") : [], labels: splitLabels(draft.labels) }); close(); }
    catch (error) { setProblem(problemText(error)); } finally { setBusy(false); }
  })()} footer={<>
    <Button onClick={close}>{t("common.cancel")}</Button>
    <Button type="submit" variant="primary" disabled={busy || !draft.title.trim()}>{t("teams.board.addCard")}</Button>
  </>}>
    <div className="board-fields">
      <label className="crew-field">{t("teams.board.cardTitle")}<input value={draft.title} maxLength={BOARD_LIMITS.title} required autoFocus onChange={(event) => set({ title: event.target.value })} placeholder={t("teams.board.titlePlaceholder")} /></label>
      <label className="crew-field">{t("teams.memory.detail")}<textarea value={draft.detail} maxLength={BOARD_LIMITS.detail} onChange={(event) => set({ detail: event.target.value })} /></label>
      <OwnerFields roster={roster} ownerId={draft.ownerId} channelId={draft.channelId} set={set} />
      <PlanFields due={draft.due} review={draft.review} set={set} />
      <WaitFields card={null} cards={cards} needs={draft.needs} labels={draft.labels} set={set} />
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    </div>
  </Dialog>;
}

/** One card: edit it, act on it (work, retry, review), read and add comments, see its moves, delete it. */
export function CardDialog({ card, cards, roster, close }: { card: BoardCard; cards: readonly BoardCard[]; roster: CrewRoster; close: () => void }) {
  const t = useT();
  const initial = { title: card.title, detail: card.detail, ownerId: card.ownerId ?? "", channelId: card.channelId ?? "", due: dateInput(card.dueAt), review: card.review, back: dateTimeInput(card.laterUntil),
    needs: card.needs.join(","), labels: card.labels.join(", ") };
  const hold = card.status === "done" || card.run ? null : holdOf(card, cards);
  const [draft, setDraft] = useState(initial);
  const backId = useId();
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
    dueAt: fromDateInput(draft.due), review: draft.review, needs: draft.needs ? draft.needs.split(",") : [], labels: splitLabels(draft.labels),
    ...(card.status === "later" ? { laterUntil: fromDateTimeInput(draft.back) } : {}) });
  const sendComment = async () => { if (comment.trim()) { await boardApi.comment(card.id, comment); setComment(""); } };
  const working = !!card.run;
  const canWork = !!owner && !working && !changed && card.ownerId === (draft.ownerId || null);

  const actions = <div className="board-actions">
    {card.status === "review" && !working && <>
      <Button size="sm" onClick={() => void act(() => boardApi.move(card.id, "done"), true)}>{t("teams.board.approve")}</Button>
      {owner && <Button size="sm" disabled={!comment.trim()} title={t("teams.board.requestHint")}
        onClick={() => void act(async () => { await sendComment(); await boardApi.work(card.id); }, true)}>{t("teams.board.requestChanges")}</Button>}
    </>}
    {card.status !== "review" && card.status !== "done" && owner && <Button size="sm" disabled={!canWork} onClick={() => void act(() => boardApi.work(card.id), true)}>
      {working ? t("teams.board.isWorking", { name: owner.name }) : t("teams.board.askWork", { name: owner.name })}</Button>}
    <Select className="board-column-pick" label={t("teams.board.column")} value={card.status} onChange={(status) => void act(() => boardApi.move(card.id, status))}
      options={BOARD_STATUSES.filter((status) => canMove(card.status, status)).map((status) => ({ value: status, label: statusLabel(status) }))} />
  </div>;

  return <Dialog title={<span className="block truncate">{card.title}</span>} onClose={close} dirty={changed || !!comment.trim()} onSubmit={() => void act(save)} footer={confirming
    ? <><span className="me-auto text-[13px]">{t("teams.board.deleteConfirm")}</span>
      <Button ref={cancelDelete} onClick={() => setConfirming(false)}>{t("common.cancel")}</Button>
      <Button variant="danger" onClick={() => void act(() => boardApi.remove(card.id), true)}>{t("teams.dept.menu.delete")}</Button></>
    : <><Button variant="ghost" className="board-delete me-auto" onClick={() => setConfirming(true)}>{t("teams.board.deleteCard")}</Button>
      <Button onClick={close}>{t("crew.editor.close")}</Button>
      <Button type="submit" variant="primary" disabled={!changed || !draft.title.trim()}>{t("common.save")}</Button></>}>
    <div className="board-fields">
      {actions}
      {hold && <p className="board-meta-line" data-tone={hold.kind === "blocked" ? "problem" : undefined}>{t(hold.kind === "blocked" ? "teams.board.blockedBy" : "teams.board.waitingFor", { title: hold.card.title })}</p>}
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      <label className="crew-field">{t("teams.board.cardTitle")}<input value={draft.title} maxLength={BOARD_LIMITS.title} required onChange={(event) => set({ title: event.target.value })} /></label>
      <label className="crew-field">{t("teams.memory.detail")}<textarea value={draft.detail} maxLength={BOARD_LIMITS.detail} onChange={(event) => set({ detail: event.target.value })} /></label>
      <OwnerFields roster={roster} ownerId={draft.ownerId} channelId={draft.channelId} set={set} />
      <PlanFields due={draft.due} review={draft.review} set={set} />
      <WaitFields card={card} cards={cards} needs={draft.needs} labels={draft.labels} set={set} />
      {card.status === "later" && <div className="crew-field"><label htmlFor={`${backId}`}>{t("teams.board.bringBack")}</label>
        <DateTimeField id={`${backId}`} mode="datetime" clearable label={t("teams.board.bringBack")} value={draft.back} onChange={(next) => set({ back: next })} /></div>}
      {card.result && <section aria-label={t("teams.board.result")} className="board-block">
        <h3>{t("teams.board.result")}</h3>
        {card.resultBy && card.resultAt && <span className="board-log-meta"><strong>{actorName(roster, card.resultBy)}</strong> {when.format(card.resultAt)}</span>}
        {/* A result is often a link or a short report: links open in the browser. */}
        <div className="board-result"><Markdown content={card.result} /></div>
        {card.versions.length > 0 && <details className="board-versions"><summary>{t("teams.board.earlier", { count: card.versions.length })}</summary>
          <ol className="board-log">{[...card.versions].reverse().map((version, index) => <li key={index}>
            <span className="board-log-meta"><strong>{actorName(roster, version.by)}</strong> {when.format(version.at)}</span>
            <span className="whitespace-pre-wrap">{version.text}</span></li>)}</ol></details>}
      </section>}
      <TeamFileResult card={card} act={act} />
      <section aria-label={t("teams.board.comments")} className="board-block">
        <h3>{t("teams.board.comments")}</h3>
        {card.comments.length > 0 && <ol className="board-log">{card.comments.map((entry) => <li key={entry.id}>
          <span className="board-log-meta"><strong>{actorName(roster, entry.by)}</strong> {when.format(entry.at)}</span>
          <span className="whitespace-pre-wrap">{entry.text}</span></li>)}</ol>}
        <div className="board-comment">
          <input aria-label={t("teams.board.comment")} value={comment} maxLength={BOARD_LIMITS.comment} placeholder={t("teams.board.addComment")}
            onChange={(event) => setComment(event.target.value)}
            onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); void act(sendComment); } }} />
          <Button disabled={!comment.trim()} onClick={() => void act(sendComment)}>{t("teams.board.comment")}</Button>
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
