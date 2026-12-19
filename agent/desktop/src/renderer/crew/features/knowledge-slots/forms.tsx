import { useId, useState } from "react";
import type { CrewRoster } from "../../../../shared.js";
import { BOARD_LIMITS } from "../../../../main/crew-features/board-model.js";
import { AUTOMATIONS_FEATURE, type AutomationsApi } from "../../../../main/crew/automations/types.js";
import { requestChat } from "../../chat/commands-bus.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { openBoard, boardApi } from "../board/state.js";
import { FormDialog, openKnowledgeDialog, useKnowledgeDialog, type KnowledgeDialog } from "./dialogs.js";
import { Button, DateTimeField, Select, today } from "../../../ui/index.js";

const automations = crewFeature<AutomationsApi>(AUTOMATIONS_FEATURE);
const problemOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
const close = () => openKnowledgeDialog(null);

/** A card's title from a message: its first line, cut to the board's limit. */
export function titleOf(text: string): string {
  const line = text.split("\n").map((entry) => entry.replace(/^[#>*\-\s]+/, "").trim()).find(Boolean) ?? "";
  return line.length > BOARD_LIMITS.title ? `${line.slice(0, BOARD_LIMITS.title - 1).trimEnd()}…` : line;
}

/** "New work": a board card from a message, for a team (channel) and an owner; the message is not copied, only the excerpt. */
function WorkDialog({ dialog, roster }: { dialog: Extract<KnowledgeDialog, { kind: "work" }>; roster: CrewRoster }) {
  const t = useT();
  const [draft, setDraft] = useState({ excerpt: dialog.text.slice(0, BOARD_LIMITS.detail), channelId: dialog.channelId ?? "", ownerId: "" });
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (change: Partial<typeof draft>) => setDraft((current) => ({ ...current, ...change }));
  const channel = roster.channels.find((entry) => entry.id === draft.channelId);
  const owners = channel ? roster.bots.filter((bot) => bot.id === channel.leadId || channel.memberIds.includes(bot.id)) : roster.bots;
  async function submit() {
    setBusy(true); setProblem("");
    try {
      const card = await boardApi.create({ title: titleOf(draft.excerpt), detail: draft.excerpt, channelId: draft.channelId || null, ownerId: draft.ownerId || null, status: "todo" });
      close();
      requestChat({ type: "toast", text: t("knowledge.toast.workAdded", { title: card.title }), undo: () => void boardApi.remove(card.id).catch(() => {}) });
    } catch (error) { setProblem(problemOf(error)); } finally { setBusy(false); }
  }
  return <FormDialog label={t("knowledge.work.title")} close={close} submit={() => void submit()} footer={<>
    <Button className="me-auto" onClick={() => { close(); openBoard(); }}>{t("knowledge.work.openBoard")}</Button>
    <Button type="submit" variant="primary" disabled={busy || !titleOf(draft.excerpt)}>{t("knowledge.work.add")}</Button>
  </>}>
    <div className="crew-field"><span>{t("knowledge.work.team")}</span>
      <Select label={t("knowledge.work.team")} value={draft.channelId} onChange={(value) => set({ channelId: value, ownerId: "" })}
        options={[{ value: "", label: t("knowledge.work.noTeam") }, ...roster.channels.map((entry) => ({ value: entry.id, label: entry.name }))]} />
    </div>
    <div className="crew-field"><span>{t("knowledge.work.owner")}</span>
      <Select label={t("knowledge.work.owner")} value={draft.ownerId} onChange={(value) => set({ ownerId: value })}
        options={[{ value: "", label: t("knowledge.work.nobody") }, ...owners.map((bot) => ({ value: bot.id, label: bot.name }))]} />
    </div>
    <label className="crew-field">{t("knowledge.work.excerpt")}
      <textarea value={draft.excerpt} maxLength={BOARD_LIMITS.detail} autoFocus onChange={(event) => set({ excerpt: event.target.value })} />
      <span className="crew-field-hint">{t("knowledge.work.excerptHint")}</span>
    </label>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </FormDialog>;
}

const pad = (value: number) => String(value).padStart(2, "0");
/** The next full hour as a datetime-local value. */
export function nextHour(now = new Date()): string {
  const at = new Date(now.getTime());
  at.setMinutes(0, 0, 0);
  at.setHours(at.getHours() + 1);
  return `${at.getFullYear()}-${pad(at.getMonth() + 1)}-${pad(at.getDate())}T${pad(at.getHours())}:${pad(at.getMinutes())}`;
}

/** "/schedule": a message for this room, sent once at a time the person picks (a one-off schedule automation). */
function ScheduleDialog({ dialog, view }: { dialog: Extract<KnowledgeDialog, { kind: "schedule" }>; view: CrewView }) {
  const t = useT();
  const [text, setText] = useState(dialog.text);
  const [when, setWhen] = useState(() => nextHour());
  const whenId = useId();
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const room = view.roster.channels.find((entry) => entry.id === dialog.chat.id)?.name ?? "";
  async function submit() {
    const at = new Date(when).getTime();
    if (!Number.isFinite(at) || at <= Date.now()) { setProblem(t("knowledge.schedule.past")); return; }
    setBusy(true); setProblem("");
    try {
      await automations.save(null, { kind: "schedule", name: titleOf(text).slice(0, 60) || t("knowledge.schedule.title"), instructions: text.trim(), chat: dialog.chat,
        schedule: { kind: "once", at }, timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone, enabled: true });
      close();
      requestChat({ type: "toast", text: t("knowledge.toast.scheduled", { when: new Date(at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) }) });
    } catch (error) { setProblem(problemOf(error)); } finally { setBusy(false); }
  }
  return <FormDialog label={t("knowledge.schedule.title")} close={close} submit={() => void submit()} footer={<>
    <Button onClick={close}>{t("knowledge.cancel")}</Button>
    <Button type="submit" variant="primary" disabled={busy || !text.trim()}>{t("knowledge.schedule.save")}</Button>
  </>}>
    <label className="crew-field">{t("knowledge.schedule.message", { room })}
      <textarea value={text} autoFocus onChange={(event) => setText(event.target.value)} />
    </label>
    <div className="crew-field"><label htmlFor={whenId}>{t("knowledge.schedule.when")}</label>
      <DateTimeField id={whenId} mode="datetime" min={today()} label={t("knowledge.schedule.when")} value={when} onChange={setWhen} />
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </FormDialog>;
}

/** The overlay that draws whichever knowledge dialog is open. */
export function KnowledgeDialogs({ view }: { view: CrewView }) {
  const dialog = useKnowledgeDialog();
  if (dialog?.kind === "work") return <WorkDialog dialog={dialog} roster={view.roster} />;
  if (dialog?.kind === "schedule") return <ScheduleDialog dialog={dialog} view={view} />;
  return null;
}
