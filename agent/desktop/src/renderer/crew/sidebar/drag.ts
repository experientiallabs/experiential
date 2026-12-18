import type { DragEvent } from "react";
import type { CrewChatKind } from "../../../shared.js";

/** What is being dragged: a bot or channel row, or a pinned bot's tile. One drag runs at a time. */
export interface DragSource { kind: CrewChatKind; id: string; from: "row" | "tile" }

// The data of a drag cannot be read until the drop, so the source lives here for dragover.
let current: DragSource | null = null;

export const dragging = (): DragSource | null => current;

export function startDrag(event: DragEvent, source: DragSource): void {
  current = source;
  event.dataTransfer.effectAllowed = "move";
  event.dataTransfer.setData("text/plain", source.id);
}

export function endDrag(): void { current = null; }
