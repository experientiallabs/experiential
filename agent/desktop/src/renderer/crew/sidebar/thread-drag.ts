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
