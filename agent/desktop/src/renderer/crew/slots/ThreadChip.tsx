import { threadChips } from "./sidebar.js";

/** The first feature chip for a thread row (`threadChips`), or nothing. Every entry's hook runs on each render. */
export function ThreadChipMark({ conversationId }: { conversationId: string }) {
  const chips = threadChips.entries().map((entry) => entry.useChip(conversationId));
  const chip = chips.find(Boolean);
  if (!chip) return null;
  return <span className="crew-thread-chip" data-tone={chip.tone} title={chip.title}>{chip.label}</span>;
}
