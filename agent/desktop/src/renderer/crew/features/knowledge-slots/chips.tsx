import { useSyncExternalStore } from "react";
import { MessageSquareText } from "lucide-react";
import type { FilesApi } from "../../../../main/crew-features/files-types.js";
import { composerChips } from "../../slots/composer.js";
import { crewFeature } from "../../view.js";

const files = crewFeature<FilesApi>("files");

/** A file comment waiting in a chat's message box as a chip; its text goes with the next message. */
export interface CommentChip { chatKey: string; commentId: string; label: string; text: string }

let chips: CommentChip[] = [];
const listeners = new Set<() => void>();
const set = (next: CommentChip[]) => { chips = next; for (const listener of listeners) listener(); };

/** Puts a comment in a chat's message box (once; a second send of the same comment changes nothing). */
export function addCommentChip(chip: CommentChip): void {
  if (!chips.some((entry) => entry.commentId === chip.commentId)) set([...chips, chip]);
}
export const commentChips = () => chips;
function dropChip(commentId: string) { set(chips.filter((entry) => entry.commentId !== commentId)); }

composerChips.register({ id: "files-comments", use: ({ chat }) => {
  const all = useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, () => chips, () => chips);
  return all.filter((chip) => chip.chatKey === `${chat.kind}:${chat.id}`).map((chip) => ({
    key: `comment-${chip.commentId}`, label: chip.label, title: chip.text, text: chip.text, icon: <MessageSquareText size={12} aria-hidden="true" />,
    // Taken out: the comment is open again on the file. Sent: it stays marked as sent from the message box.
    remove: () => { dropChip(chip.commentId); void files.setComment(chip.commentId, "open").catch(() => {}); },
    sent: () => dropChip(chip.commentId),
  }));
} });
