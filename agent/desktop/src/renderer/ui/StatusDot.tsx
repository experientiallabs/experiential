import type { ReactNode } from "react";

/** What a status dot means. Waiting for the person is warning (amber), never accent or danger. */
export type Status = "on" | "working" | "waiting" | "off" | "error";

/** An 8px status dot with the words beside it in muted text; the dot alone is decoration, the words carry it. */
export function StatusDot({ status, children, className }: { status: Status; children?: ReactNode; className?: string }) {
  return <span className={["ui-status", className].filter(Boolean).join(" ")} data-status={status}>
    <i aria-hidden="true" />
    {children}
  </span>;
}

/**
 * A count, not a pill: tabular muted number beside a label ("Threads 3"). `tone="attention"` is the
 * one filled form, an accent-soft count for unread things. Hidden at zero; 100 and above read "99+".
 */
export function Badge({ count, tone = "quiet", label }: { count: number; tone?: "quiet" | "attention"; label?: string }) {
  if (count <= 0) return null;
  return <span className="ui-badge" data-tone={tone} aria-label={label ?? `${count}`}>{count > 99 ? "99+" : count}</span>;
}
