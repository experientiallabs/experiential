import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";

/** The conversation's raw run events, one run per section, for when something looks wrong. */
export function Inspector({ turns, close }: { turns: Turn[]; close(): void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  const text = turns.map((turn) => `# run ${turn.id}\n${turn.events.map((event) => JSON.stringify(event)).join("\n")}`).join("\n\n");
  return <dialog ref={dialog} className="crew-dialog crew-inspector" aria-label={t("chatui.inspector.title")} onClose={close} onCancel={close}>
    <header className="flex items-center gap-2 border-b border-line px-5 py-3">
      <h2 className="text-[15px] font-semibold">{t("chatui.inspector.title")}</h2>
      <span className="text-[12px] text-muted">{t("chatui.inspector.counts", { runs: turns.length, events: turns.reduce((sum, turn) => sum + turn.events.length, 0) })}</span>
      <button type="button" className="crew-quiet ms-auto" onClick={() => void window.desktop.copyText(text)}>{t("chatui.inspector.copyAll")}</button>
      <button type="button" className="crew-icon" aria-label={t("chatui.inspector.close")} onClick={() => dialog.current?.close()}><X size={15} /></button>
    </header>
    <pre className="crew-raw max-h-[70vh] overflow-auto p-5 text-[12px]">{text || t("chatui.inspector.empty")}</pre>
  </dialog>;
}
