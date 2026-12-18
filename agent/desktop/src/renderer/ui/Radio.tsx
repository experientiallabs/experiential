import { useId, type ReactNode } from "react";

export interface RadioOption<T extends string> { value: T; label: ReactNode; description?: ReactNode; disabled?: boolean }

/**
 * A vertical list of exclusive choices with room for a description under each (use Segmented when the
 * labels are short and fit on one row). Native radios drawn with tokens, 16px, accent dot.
 */
export function RadioGroup<T extends string>({ value, options, onChange, label, className }: {
  value: T | null; options: readonly RadioOption<T>[]; onChange(value: T): void; label: string; className?: string;
}) {
  const name = useId();
  return <div role="radiogroup" aria-label={label} className={["ui-radio-group", className].filter(Boolean).join(" ")}>
    {options.map((option) => <label key={option.value} className="ui-check" data-disabled={option.disabled || undefined}>
      <input type="radio" className="ui-radio" name={name} value={option.value} checked={option.value === value} disabled={option.disabled}
        onChange={() => onChange(option.value)} />
      <span className="ui-check-copy">
        <span className="ui-check-label">{option.label}</span>
        {option.description && <span className="ui-check-description">{option.description}</span>}
      </span>
    </label>)}
  </div>;
}
