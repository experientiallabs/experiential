import { Crown } from "lucide-react";

/**
 * The Chief of Staff's crown. On an avatar it sits in the bottom-right corner, so its parent must be
 * positioned (`position: relative`); `inline` places it in a line of text instead.
 */
export function ChiefBadge({ size = 14, inline = false }: { size?: number; inline?: boolean }) {
  return <span className="crew-chief-badge" data-inline={inline ? "" : undefined} role="img" aria-label="Chief of Staff" title="Chief of Staff"
    style={{ width: size, height: size }}>
    <Crown size={Math.round(size * 0.68)} strokeWidth={2.25} aria-hidden="true" />
  </span>;
}

/** "Chief of Staff" as plain muted text, beside a name. */
export function ChiefLabel() {
  return <span className="crew-chief-label">Chief of Staff</span>;
}
