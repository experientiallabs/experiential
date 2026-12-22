/** "What should happen?": the user describes it, the chosen bot sets it up with its trigger tool. */
import { useState, type FormEvent } from "react";
import { Send } from "lucide-react";
import { Button, Dialog } from "../../ui/index.js";
import type { CrewChat } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { chatChoices, problemText } from "./logic.js";
import { closePage, setPage } from "./store.js";
import { areaClass, ChatSelect } from "./ui.js";

/** The message the bot receives; the prefix makes clear it should set something up, not do it now. */
export const newAutomationPrompt = (text: string) => `Set up an automation: ${text.trim()}`;

export function NewAutomation({ view, preset, text: initial }: { view: CrewView; preset?: CrewChat; text?: string }) {
  const t = useT();
  const [text, setText] = useState(initial ?? "");
  const [chat, setChat] = useState<CrewChat | null>(preset ?? view.selected ?? chatChoices(view.roster)[0]?.chat ?? null);
  const [busy, setBusy] = useState(false);
  async function submit(event?: FormEvent) {
    event?.preventDefault();
    if (!chat || !text.trim() || busy) return;
    setBusy(true);
    try {
      // The run starts in the background; the chat shows its progress and the bot's trigger card.
      const sent = window.desktop.crew.send(chat, newAutomationPrompt(text));
      view.select(chat);
      closePage();
      await sent;
      void view.refresh();
    } catch (error) { view.report(problemText(error)); } finally { setBusy(false); }
  }
  return <Dialog title={t("automations.new.title")} onClose={() => setPage({ editing: null })} onSubmit={() => void submit()} dirty={!!text.trim() && text !== initial}
    footer={<>
      <Button variant="ghost" className="me-auto" onClick={() => setPage({ editing: { kind: "editor", id: null, preset: { chat: chat ?? undefined } } })}>{t("automations.new.yourself")}</Button>
      {/* One primary action; the editor is the quiet way round. A disabled button says what it waits for. */}
      <Button type="submit" variant="primary" icon={<Send size={14} />} disabled={busy || !chat || !text.trim()} title={!text.trim() ? t("automations.new.describe") : undefined}>{t("automations.new.setUp")}</Button>
    </>}>
    <div className="flex flex-col gap-3">
      <textarea autoFocus value={text} maxLength={2000} className={`${areaClass()} min-h-[96px]`} placeholder={t("automations.new.describe")} aria-label={t("automations.new.describe")}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void submit(); } }} />
      <div className="flex items-center gap-2 text-xs text-muted">{t("automations.editor.who")}
        <ChatSelect roster={view.roster} label={t("automations.editor.who")} value={chat} onChange={setChat} />
      </div>
      {!chat && <p className="text-xs text-muted">{t("automations.new.createBotFirst")}</p>}
    </div>
  </Dialog>;
}
