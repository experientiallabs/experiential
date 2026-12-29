import type { HTMLAttributes, ReactNode } from "react";

/** How much room a card gives its content: `normal` for a card with a head and body, `compact` for a one-line strip, `flush` for a frame that fills it. */
export type CardPadding = "normal" | "compact" | "flush";

/**
 * The one transcript card: what the agent made, asked or did, shown in the conversation (its plan,
 * its steps, a question). Grey fill, the surface radius, no border, no shadow, never a card in a card. Its actions go
 * in `CardActions` as ghost buttons; a submit inside a form card may be the one primary.
 */
export function Card({ as: Tag = "section", padding = "normal", className, children, ...rest }: HTMLAttributes<HTMLElement> & {
  as?: "section" | "figure" | "div" | "details";
  padding?: CardPadding;
  children?: ReactNode;
}) {
  return <Tag className={className ? `ui-card ${className}` : "ui-card"} data-padding={padding === "normal" ? undefined : padding} {...rest}>{children}</Tag>;
}

/** A card's row of actions: ghost `Button size="sm"`s, the first label lined up with the card's text. */
export function CardActions({ className, children, ...rest }: HTMLAttributes<HTMLDivElement> & { children?: ReactNode }) {
  return <div className={className ? `ui-card-actions ${className}` : "ui-card-actions"} {...rest}>{children}</div>;
}
