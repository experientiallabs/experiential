import { useId, type KeyboardEvent, type ReactNode } from "react";

export interface SegmentOption<T extends string> { value: T; label: string; icon?: ReactNode; disabled?: boolean }

/**
 * Two to four mutually exclusive choices shown at once (Per bot / Shared, Light / Dark / System):
 * a 6px track with 2px padding and 6px segments, 28px tall, 12px text. A radio group for assistive
 * tech; arrow keys move and select.
 */
export function Segmented<T extends string>({ value, options, onChange, label, size = "md", className }: {
  value: T; options: readonly SegmentOption<T>[]; onChange(value: T): void; label: string; size?: "sm" | "md"; className?: string;
}) {
  const name = useId();
  function keyDown(event: KeyboardEvent<HTMLDivElement>) {
    const enabled = options.filter((option) => !option.disabled);
    const at = enabled.findIndex((option) => option.value === value);
    const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 0;
    if (!step || !enabled.length) return;
    event.preventDefault();
    const next = enabled[(at + step + enabled.length) % enabled.length]!;
    onChange(next.value);
    event.currentTarget.querySelector<HTMLElement>(`[data-value="${CSS.escape(next.value)}"]`)?.focus();
  }
  return <div role="radiogroup" aria-label={label} className={["ui-segmented", className].filter(Boolean).join(" ")} data-size={size} onKeyDown={keyDown}>
    {options.map((option) => <button key={option.value} type="button" role="radio" name={name} data-value={option.value}
      aria-checked={option.value === value} tabIndex={option.value === value ? 0 : -1} disabled={option.disabled}
      onClick={() => onChange(option.value)}>
      {option.icon && <span aria-hidden="true" className="ui-segmented-icon">{option.icon}</span>}
      {option.label}
    </button>)}
  </div>;
}
