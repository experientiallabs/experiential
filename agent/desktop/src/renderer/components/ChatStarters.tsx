import { clsx } from "clsx";
import type { Starter } from "../../home.js";

/** Suggested starts for a new conversation: a request for the message box, or a recent conversation to pick up. */
export function ChatStarters({ starters, onPick, columns = 2, testId = "chat-starters" }: {
  starters: readonly Starter[];
  onPick: (starter: Starter) => void;
  /** One column in a narrow panel, two on a page. */
  columns?: 1 | 2;
  testId?: string;
}) {
  return (
    <div className={clsx("grid gap-2", columns === 2 && "sm:grid-cols-2")} data-testid={testId}>
      {starters.map((starter) => (
        <button
          className="rounded-[10px] border border-line px-3.5 py-3 text-start text-[13.5px] leading-5 text-ink-soft transition-colors hover:bg-hover hover:text-ink"
          key={starter.label}
          onClick={() => onPick(starter)}
          type="button"
        >
          {starter.label}
        </button>
      ))}
    </div>
  );
}
