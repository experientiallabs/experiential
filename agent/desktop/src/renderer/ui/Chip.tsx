import type { ButtonHTMLAttributes, ReactNode } from "react";

/**
 * The one quiet chip: 24px, 6px radius, hover tint, no border and no fill at rest. A button when it
 * does something, a span when it only labels. Never a pill, never colored per item.
 */
export function Chip({ children, icon, trailing, selected, onClick, className, ...rest }: Omit<ButtonHTMLAttributes<HTMLButtonElement>, "children"> & {
  children: ReactNode; icon?: ReactNode; trailing?: ReactNode; selected?: boolean;
}) {
  const inner = <>
    {icon && <span className="ui-chip-icon" aria-hidden="true">{icon}</span>}
    <span className="ui-chip-label">{children}</span>
    {trailing && <span className="ui-chip-icon" aria-hidden="true">{trailing}</span>}
  </>;
  const classes = ["ui-chip", className].filter(Boolean).join(" ");
  if (!onClick && rest.type === undefined) return <span className={classes} data-selected={selected || undefined}>{inner}</span>;
  return <button type="button" className={classes} data-selected={selected || undefined} aria-pressed={selected} onClick={onClick} {...rest}>{inner}</button>;
}
