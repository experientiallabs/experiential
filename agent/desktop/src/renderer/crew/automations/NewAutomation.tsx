/** "What should happen?": the user describes it, the chosen bot sets it up with its trigger tool. */
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Send, X } from "lucide-react";
import type { CrewChat } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { chatChoices, problemText } from "./logic.js";
import { closePage, setPage } from "./store.js";
import { ChatSelect } from "./ui.js";

/** The message the bot receives; the prefix makes clear it should set something up, not do it now. */
export const newAutomationPrompt = (text: string) => `Set up an automation: ${text.trim()}`;

export function NewAutomation({ view, preset, text: initial }: { view: CrewView; preset?: CrewChat; text?: string }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [text, setText] = useState(initial ?? "");
  const [chat, setChat] = useState<CrewChat | null>(preset ?? view.selected ?? chatChoices(view.roster)[0]?.chat ?? null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { dialog.current?.showModal(); }, []);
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
  return <dialog ref={dialog} className="crew-dialog" aria-label={t("automations.newAutomation")} onClose={() => setPage({ editing: null })}>
    <form onSubmit={(event) => void submit(event)}>
      <header><h2>{t("automations.new.title")}</h2><button type="button" className="icon-button ml-auto" aria-label={t("automations.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      <div className="crew-fields">
        <label className="crew-field"><span className="sr-only">{t("automations.new.describe")}</span>
          <textarea autoFocus value={text} maxLength={2000} className="min-h-[96px]!" placeholder={t("automations.new.describe")}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void submit(); } }} />
        </label>
        <div className="flex items-center gap-2 text-xs text-muted">{t("automations.editor.who")}
          <ChatSelect roster={view.roster} label={t("automations.editor.who")} value={chat} onChange={setChat} />
        </div>
        {!chat && <p className="text-xs text-muted">{t("automations.new.createBotFirst")}</p>}
      </div>
      <footer>
        <button type="button" className="mr-auto text-xs text-muted hover:text-ink" onClick={() => setPage({ editing: { kind: "editor", id: null, preset: { chat: chat ?? undefined } } })}>{t("automations.new.yourself")}</button>
        <button type="submit" className="button primary" disabled={busy || !chat || !text.trim()}><Send size={14} />{t("automations.new.setUp")}</button>
      </footer>
    </form>
  </dialog>;
}
