import type { Starter } from "../../home.js";

/**
 * Suggested starts for a new conversation, a plain list above the composer: a request for the message
 * box, or a recent conversation to pick up. No tiles: the text sits on the column's own left edge.
 */
export function ChatStarters({ starters, onPick, testId = "chat-starters" }: {
  starters: readonly Starter[];
  onPick: (starter: Starter) => void;
  testId?: string;
}) {
  return (
    <ul className="-mx-2 flex flex-col" data-testid={testId}>
      {starters.map((starter) => (
        <li key={starter.label}>
          <button
            className="w-full truncate rounded-control px-2 py-1.5 text-start text-body text-ink-soft transition-colors hover:bg-hover hover:text-ink"
            onClick={() => onPick(starter)}
            title={starter.label}
            type="button"
          >
            {starter.label}
          </button>
        </li>
      ))}
    </ul>
  );
}
