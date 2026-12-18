import type { ReactNode } from "react";

/**
 * The one empty state: a single short muted line and at most one action. Left-aligned inside lists
 * and panels, centered on a full page. No illustration, no title-plus-paragraph, no stacked icons.
 */
export function EmptyState({ children, action, layout = "list", icon }: { children: ReactNode; action?: ReactNode; layout?: "list" | "page"; icon?: ReactNode }) {
  return <div className="ui-empty" data-layout={layout}>
    {icon && layout === "page" && <span className="ui-empty-icon" aria-hidden="true">{icon}</span>}
    <p>{children}</p>
    {action}
  </div>;
}
