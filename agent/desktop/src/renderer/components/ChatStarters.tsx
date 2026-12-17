import { clsx } from "clsx";

/** Suggested prompts for a new conversation. */
export function ChatStarters({ starters, onPick, columns = 2, testId = "chat-starters" }: {
  starters: readonly string[];
  onPick: (starter: string) => void;
  /** One column in a narrow panel, two on a page. */
  columns?: 1 | 2;
  testId?: string;
}) {
  return (
    <div className={clsx("grid gap-2", columns === 2 && "sm:grid-cols-2")} data-testid={testId}>
      {starters.map((starter) => (
        <button
          className="rounded-[10px] border border-line px-3.5 py-3 text-left text-[13.5px] leading-5 text-ink-soft transition-colors hover:bg-hover hover:text-ink"
          key={starter}
          onClick={() => onPick(starter)}
          type="button"
        >
          {starter}
        </button>
      ))}
    </div>
  );
}
