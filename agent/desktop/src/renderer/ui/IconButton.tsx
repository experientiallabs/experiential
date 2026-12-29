import { forwardRef, type ButtonHTMLAttributes, type ReactNode } from "react";

/**
 * A square icon-only button with a 6px radius (never a circle): 28px by default, 24px in dense rows,
 * 32px beside md buttons. `label` is required; it names the button for screen readers and the tooltip.
 */
export const IconButton = forwardRef<HTMLButtonElement, Omit<ButtonHTMLAttributes<HTMLButtonElement>, "children"> & {
  label: string; icon: ReactNode; size?: 24 | 28 | 32; tone?: "default" | "danger"; pressed?: boolean;
}>(function IconButton({ label, icon, size = 28, tone = "default", pressed, className, type = "button", title, ...rest }, ref) {
  return <button ref={ref} type={type} aria-label={label} title={title ?? label} aria-pressed={pressed}
    className={["ui-icon-button", className].filter(Boolean).join(" ")} data-size={size} data-tone={tone === "danger" ? "danger" : undefined} {...rest}>
    {icon}
  </button>;
});
