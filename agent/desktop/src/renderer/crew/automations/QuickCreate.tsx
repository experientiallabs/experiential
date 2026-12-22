/** GP-19: clicking an empty time on the calendar opens a small form for a one-off run there; More options opens the full editor. */
import { useState } from "react";
import type { CrewChat, CrewRoster } from "../../../shared.js";
import { Button, Popover } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { problemText } from "./logic.js";
import { act, api, setPage } from "./store.js";
import { areaClass, ChatSelect, fieldClass } from "./ui.js";

export interface QuickSlot { at: number; chat: CrewChat | undefined; x: number; y: number }

export function QuickCreate({ slot, roster, timeZone, timeText, close }: { slot: QuickSlot; roster: CrewRoster; timeZone: string; timeText: string; close: () => void }) {
  const t = useT();
  const [name, setName] = useState("");
  const [instructions, setInstructions] = useState("");
  const [chat, setChat] = useState<CrewChat | null>(slot.chat ?? null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const ready = !!name.trim() && !!instructions.trim() && !!chat && !busy;
  async function create() {
    if (!ready || !chat) return;
    setBusy(true); setProblem("");
    try {
      const saved = await act(() => api.save(null, { kind: "schedule", name: name.trim(), instructions: instructions.trim(), chat, timeZone, schedule: { kind: "once", at: slot.at } }));
      close();
      setPage({ panel: saved.id });
    } catch (error) { setProblem(problemText(error)); setBusy(false); }
  }
  const more = () => { close(); setPage({ editing: { kind: "editor", id: null, preset: { chat: chat ?? undefined, at: slot.at, kind: "schedule" } } }); };
  return <Popover anchor={{ x: slot.x, y: slot.y }} side="right" close={close} width={300} label={t("automations.quick.title", { time: timeText })}>
    <form className="flex flex-col gap-2 p-3" onSubmit={(event) => { event.preventDefault(); void create(); }}>
      <p className="text-[13px] font-medium">{t("automations.quick.title", { time: timeText })}</p>
      <input autoFocus aria-label={t("automations.editor.name")} placeholder={t("automations.editor.name")} maxLength={120} className={fieldClass} value={name} onChange={(event) => setName(event.target.value)} />
      <textarea aria-label={t("automations.quick.does")} placeholder={t("automations.quick.does")} maxLength={4000} className={`${areaClass()} min-h-[64px]`} value={instructions} onChange={(event) => setInstructions(event.target.value)} />
      <ChatSelect roster={roster} label={t("automations.editor.who")} value={chat} onChange={setChat} />
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      <div className="flex items-center gap-2 pt-1">
        <Button size="sm" variant="ghost" className="me-auto" onClick={more}>{t("automations.quick.more")}</Button>
        <Button size="sm" type="submit" variant="primary" disabled={!ready}>{t("automations.editor.create")}</Button>
      </div>
    </form>
  </Popover>;
}
