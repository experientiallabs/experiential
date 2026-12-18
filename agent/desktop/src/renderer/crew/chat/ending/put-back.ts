import type { PutBackResult, TurnChanges } from "../../../../crew-chat-activity-types.js";
import type { Turn } from "../../../../shared.js";

/** Whether a finished turn asked to write or edit a file (only those turns ask the host for their changes). */
export function turnWroteFiles(turn: Turn): boolean {
  if (!turn.events.some((event) => event.type === "run_end")) return false;
  return turn.events.some((event) => event.type === "tool_start" && (event.name === "write" || event.name === "edit"));
}

/** Files a Put back would restore: changed since the turn, with a copy kept. */
export function restorable(changes: TurnChanges | null): number {
  return changes ? changes.files.filter((file) => file.changed && !file.gap).length : 0;
}

/** One plain line about what putting back (or Undo) did. */
export function resultLine(result: PutBackResult, undo: boolean): string {
  const done = result.restored.length + result.deleted.length;
  const head = undo ? (done ? "Files brought back." : "Nothing to bring back.") : (done ? "Files put back." : "No files were put back.");
  if (result.skipped.length === 0) return head;
  const names = result.skipped.map((entry) => entry.path).slice(0, 3).join(", ");
  const more = result.skipped.length > 3 ? ` and ${result.skipped.length - 3} more` : "";
  return `${head} Left as they are: ${names}${more}.`;
}
