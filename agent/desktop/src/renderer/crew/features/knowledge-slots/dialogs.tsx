import { useEffect, useRef, useSyncExternalStore, type ReactNode } from "react";
import { X } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import { useT } from "../../locales/use-locale.js";

/**
 * The dialogs the chat's knowledge entries open (new work from a message, a scheduled room
 * message): one at a time, drawn by one overlay.
 */
export type KnowledgeDialog =
  | { kind: "work"; text: string; channelId: string | null; speakerId: string | null }
  | { kind: "schedule"; chat: CrewChat; text: string };

let open: KnowledgeDialog | null = null;
const listeners = new Set<() => void>();
export function openKnowledgeDialog(dialog: KnowledgeDialog | null): void { open = dialog; for (const listener of listeners) listener(); }
export function useKnowledgeDialog(): KnowledgeDialog | null {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, () => open, () => null);
}

/** A modal form with the app's dialog frame: heading, close, fields and a footer. */
export function FormDialog({ label, close, submit, footer, children }: { label: string; close(): void; submit(): void; footer: ReactNode; children: ReactNode }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} className="crew-dialog" aria-label={label} onClose={close}>
    <form onSubmit={(event) => { event.preventDefault(); submit(); }}>
      <header><h2>{label}</h2><button type="button" className="icon-button ms-auto" aria-label={t("knowledge.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      <div className="crew-fields">{children}</div>
      <footer className="justify-end">{footer}</footer>
    </form>
  </dialog>;
}
