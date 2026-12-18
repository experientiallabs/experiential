import { forwardRef, type ButtonHTMLAttributes, type ReactNode } from "react";

export type ButtonVariant = "primary" | "secondary" | "ghost" | "danger";
export type ButtonSize = "sm" | "md";

/** The class list for a button, for the rare element that must look like one without being a Button (a label, a link). */
export function buttonClass(variant: ButtonVariant = "secondary", size: ButtonSize = "md", extra?: string): string {
  return ["button", variant === "secondary" ? "" : variant, size === "sm" ? "sm" : "", extra ?? ""].filter(Boolean).join(" ");
}

/**
 * The one button. md is 32px (dialogs, settings, pages), sm is 28px (cards, headers, the composer); all
 * variants share the height scale and one neutral disabled style. At most one primary per surface.
 */
export const Button = forwardRef<HTMLButtonElement, ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant; size?: ButtonSize; icon?: ReactNode;
}>(function Button({ variant = "secondary", size = "md", icon, className, type = "button", children, ...rest }, ref) {
  return <button ref={ref} type={type} className={buttonClass(variant, size, className)} {...rest}>
    {icon && <span className="ui-button-icon" aria-hidden="true">{icon}</span>}
    {children}
  </button>;
});
