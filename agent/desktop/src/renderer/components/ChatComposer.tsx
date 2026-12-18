import { clsx } from "clsx";
import { ArrowUp, Square } from "lucide-react";
import type { ClipboardEvent, ReactNode, Ref } from "react";
import { queuesFollowUp } from "../steering.js";

/** A message field with send, stop, and host-supplied tools and status. */
export function ChatComposer({
  value,
  onChange,
  onSubmit,
  running,
  onStop,
  onQueue,
  stopDisabled = false,
  sendDisabled = false,
  placeholder,
  ariaLabel = "Message",
  inputRef,
  formRef,
  rows = 3,
  above,
  attachments,
  tools,
  status,
  statusTestId,
  runningAction,
  onPaste,
  onFocus,
  className,
  innerClassName,
  testId = "conversation-composer",
  size = "default"
}: {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  running: boolean;
  onStop?: () => void;
  /**
   * Queues the text as a follow-up for after the running turn (Tab, Alt+Enter or Cmd/Ctrl+Enter, the
   * shared steering keys). Without it those keys keep their usual meaning. Enter still calls `onSubmit`,
   * which steers the running turn.
   */
  onQueue?: () => void;
  stopDisabled?: boolean;
  sendDisabled?: boolean;
  placeholder: string;
  ariaLabel?: string;
  inputRef?: Ref<HTMLTextAreaElement>;
  formRef?: Ref<HTMLFormElement>;
  rows?: number;
  /** Above the box: gates, notices, an error the surface shows. */
  above?: ReactNode;
  /** Inside the box, above the field: attached files and uploads. */
  attachments?: ReactNode;
  /** The row's left side: attach, the model picker, toggles. */
  tools?: ReactNode;
  /** The row's status line (cost, "Reconnecting"). */
  status?: ReactNode;
  statusTestId?: string;
  /** Beside Stop while running (a send action). */
  runningAction?: ReactNode;
  onPaste?: (event: ClipboardEvent<HTMLTextAreaElement>) => void;
  onFocus?: () => void;
  className?: string;
  /** A wrapper inside the form around everything (a centered column). */
  innerClassName?: string;
  testId?: string;
  /** "compact" is the narrower panel's reading size (13px instead of 15px). */
  size?: "default" | "compact";
}) {
  const compact = size === "compact";
  const content = (
    <>
      {above}
      <div className={clsx("border border-line-strong bg-surface focus-within:border-line-focus", compact ? "rounded-[16px]" : "rounded-[16px]")}>
        {attachments}
        <textarea
          aria-label={ariaLabel}
          className={clsx(
            "block w-full resize-none overflow-y-auto bg-transparent text-ink outline-0 placeholder:text-muted-2",
            compact ? "min-h-[56px] px-4 pb-1 pt-3 text-[13.5px] leading-[1.5]" : "min-h-[76px] px-5 pb-1 pt-3.5 text-[15px] leading-[1.55]"
          )}
          onChange={(event) => onChange(event.target.value)}
          onFocus={onFocus}
          onKeyDown={(event) => {
            if (event.nativeEvent.isComposing) return;
            if (onQueue && value.trim() && queuesFollowUp(event, running)) {
              event.preventDefault();
              onQueue();
              return;
            }
            // Esc with an empty box stops the running turn; with text it leaves the box.
            if (event.key === "Escape" && running && onStop && !stopDisabled) {
              event.preventDefault();
              if (value) event.currentTarget.blur(); else onStop();
              return;
            }
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              onSubmit();
            }
          }}
          onPaste={onPaste}
          placeholder={placeholder}
          ref={inputRef}
          rows={rows}
          value={value}
        />
        <div className={clsx("flex items-center gap-1", compact ? "px-2 pb-2 pt-0.5" : "px-2.5 pb-2.5 pt-1")}>
          {tools}
          <div className="min-w-0 flex-1 break-words px-1.5 text-[12px] leading-4 text-muted" data-testid={statusTestId} role="status">
            {status}
          </div>
          {running ? (
            <>
              {runningAction}
              <button
                aria-label="Stop"
                className={clsx("grid shrink-0 place-items-center rounded-full bg-ink text-on-ink transition-opacity hover:opacity-85 disabled:opacity-40", compact ? "h-8 w-8" : "h-9 w-9")}
                disabled={stopDisabled || onStop === undefined}
                onClick={onStop}
                type="button"
              >
                <Square aria-hidden className="fill-current" size={compact ? 11 : 12} strokeWidth={0} />
              </button>
            </>
          ) : (
            <button
              aria-label="Send"
              className={clsx("grid shrink-0 place-items-center rounded-full bg-accent text-on-accent transition-opacity hover:opacity-85 disabled:cursor-default disabled:opacity-25", compact ? "h-8 w-8" : "h-9 w-9")}
              disabled={sendDisabled}
              type="submit"
            >
              <ArrowUp aria-hidden size={compact ? 16 : 18} strokeWidth={2.2} />
            </button>
          )}
        </div>
      </div>
    </>
  );
  return (
    <form
      className={className}
      data-testid={testId}
      ref={formRef}
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      {innerClassName === undefined ? content : <div className={innerClassName}>{content}</div>}
    </form>
  );
}
