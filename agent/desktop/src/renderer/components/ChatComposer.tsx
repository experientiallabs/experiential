import { clsx } from "clsx";
import { ArrowUp, Square } from "lucide-react";
import type { ClipboardEvent, ReactNode, Ref } from "react";
import { IconButton } from "../ui/index.js";
import { queuesFollowUp } from "../steering.js";
import { useT } from "../crew/locales/use-locale.js";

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
  ariaLabel,
  inputRef,
  formRef,
  rows = 3,
  above,
  inside,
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
  /** The box's top strip, above the field: waiting messages (the shared `QueueList`). */
  inside?: ReactNode;
  /** Inside the box, above the field: attached files and uploads. */
  attachments?: ReactNode;
  /** The row's left side: attach, the model picker, toggles. */
  tools?: ReactNode;
  /** The row's status line (cost, "Reconnecting"). */
  status?: ReactNode;
  statusTestId?: string;
  /** The send slot while running once the box has text (a steer action); Stop holds the slot while it is empty. */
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
  const t = useT();
  const compact = size === "compact";
  const content = (
    <>
      {above}
      <div className="composer-box rounded-surface border border-line-strong bg-surface focus-within:border-line-focus">
        {inside}
        {attachments}
        <textarea
          aria-label={ariaLabel ?? t("chatui.composer.field")}
          className={clsx(
            "composer-field block w-full resize-none overflow-y-auto bg-transparent text-ink placeholder:text-muted-2",
            compact ? "min-h-[56px] px-3 pb-1 pt-3 text-body" : "min-h-[76px] px-4 pb-1 pt-3 text-chat"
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
          <div className="min-w-0 flex-1 break-words px-1.5 text-meta text-muted" data-testid={statusTestId} role="status">
            {status}
          </div>
          {/* One button in the send slot, as in Crew: Stop while it runs and the box is empty, Send once there is text. */}
          {running && !value.trim() ? (
            <IconButton
              className="composer-stop"
              disabled={stopDisabled || onStop === undefined}
              icon={<Square aria-hidden className="fill-current" size={11} strokeWidth={0} />}
              label={t("chatui.composer.stop")}
              title={t("chatui.composer.stopHint")}
              onClick={onStop}
              size={32}
            />
          ) : running && runningAction ? (
            runningAction
          ) : (
            <IconButton
              className="composer-send"
              disabled={sendDisabled}
              icon={<ArrowUp aria-hidden size={16} strokeWidth={2.2} />}
              label={t("chatui.message.send")}
              size={32}
              type="submit"
            />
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
