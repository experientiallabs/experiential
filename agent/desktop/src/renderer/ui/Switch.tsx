import { forwardRef, type InputHTMLAttributes } from "react";

/**
 * The one on/off switch: 32x18, a native checkbox with `role="switch"`, accent track when on. Settings
 * rows pair it with their title (pass `aria-labelledby` or `label`); it applies at once, no Save.
 */
export const Switch = forwardRef<HTMLInputElement, Omit<InputHTMLAttributes<HTMLInputElement>, "type" | "role"> & { label?: string }>(
  function Switch({ label, className, ...rest }, ref) {
    return <input ref={ref} type="checkbox" role="switch" aria-label={label} className={["ui-switch", className].filter(Boolean).join(" ")} {...rest} />;
  });
