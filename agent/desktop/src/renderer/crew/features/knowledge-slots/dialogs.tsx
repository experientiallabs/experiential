import { useSyncExternalStore, type ReactNode } from "react";
import type { CrewChat } from "../../../../shared.js";
import { Dialog } from "../../../ui/index.js";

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
export function FormDialog({ label, close, submit, footer, children, dirty }: { label: string; close(): void; submit(): void; footer: ReactNode; children: ReactNode; dirty?: boolean }) {
  return <Dialog className="knowledge-form" title={label} onClose={close} onSubmit={() => submit()} footer={footer} dirty={dirty}>
    <div className="crew-fields">{children}</div>
  </Dialog>;
}
