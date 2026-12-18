import type { DragEvent } from "react";

/** A thread being dragged onto a folder of its bot. Kept apart from bot and channel drags so their rows never accept it. */
export interface ThreadDrag { botId: string; conversationId: string; folder: string | null }

let current: ThreadDrag | null = null;

export const draggingThread = (): ThreadDrag | null => current;

export function startThreadDrag(event: DragEvent, source: ThreadDrag): void {
  current = source;
  event.dataTransfer.effectAllowed = "move";
  event.dataTransfer.setData("text/plain", source.conversationId);
}

export function endThreadDrag(): void { current = null; }

/** Whether a drop target of this bot (a folder, or the remove slot when `folder` is null) takes the dragged thread. */
export function threadDropAccepts(source: ThreadDrag | null, botId: string, folder: string | null): boolean {
  return !!source && source.botId === botId && source.folder !== folder;
}

/** A folder row being dragged to a new place among its bot's folders (N-152). */
export interface FolderDrag { botId: string; folderId: string }
let folderDrag: FolderDrag | null = null;
export const draggingFolder = (): FolderDrag | null => folderDrag;
export function startFolderDrag(event: DragEvent, source: FolderDrag): void {
  folderDrag = source;
  event.dataTransfer.effectAllowed = "move";
  event.dataTransfer.setData("text/plain", source.folderId);
}
export function endFolderDrag(): void { folderDrag = null; }

/** How many places a folder moves when dropped before or after another (0: it stays). */
export function folderMoveBy(order: readonly string[], folderId: string, targetId: string, edge: "before" | "after"): number {
  const from = order.indexOf(folderId), target = order.indexOf(targetId);
  if (from < 0 || target < 0 || from === target) return 0;
  const to = edge === "before" ? (target > from ? target - 1 : target) : (target > from ? target : target + 1);
  return to - from;
}
