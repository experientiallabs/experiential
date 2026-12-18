import { forwardRef, useEffect, useRef, type InputHTMLAttributes, type ReactNode } from "react";

/**
 * A labeled checkbox: the native input (so forms, keyboard and screen readers work) drawn with tokens,
 * 16px, 4px corner, accent fill when checked, never OS blue. `indeterminate` shows a dash.
 */
export const Checkbox = forwardRef<HTMLInputElement, Omit<InputHTMLAttributes<HTMLInputElement>, "type"> & {
  label: ReactNode; description?: ReactNode; indeterminate?: boolean;
}>(function Checkbox({ label, description, indeterminate = false, className, ...rest }, ref) {
  const own = useRef<HTMLInputElement | null>(null);
  useEffect(() => { if (own.current) own.current.indeterminate = indeterminate; }, [indeterminate]);
  return <label className={["ui-check", className].filter(Boolean).join(" ")} data-disabled={rest.disabled || undefined}>
    <input ref={(node) => { own.current = node; if (typeof ref === "function") ref(node); else if (ref) ref.current = node; }} type="checkbox" className="ui-check-box" {...rest} />
    <span className="ui-check-copy">
      <span className="ui-check-label">{label}</span>
      {description && <span className="ui-check-description">{description}</span>}
    </span>
  </label>;
});
