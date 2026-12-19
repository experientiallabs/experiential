import type { ReactNode } from "react";

/**
 * An inline action on a transcript card or line: memory's Undo, a check-back's Cancel, an
 * automation's Pause · Edit · Undo, saved steps' Forget. Every card's quiet link (`.crew-card-link`:
 * muted, ink on hover), so adjacent lines never mix bold ink, grey and accent.
 */
export function CardLink({ children, onClick, disabled, label }: { children: ReactNode; onClick(): void; disabled?: boolean; label?: string }) {
  return <button type="button" className="crew-card-link shrink-0" aria-label={label} disabled={disabled}
    onClick={(event) => { event.stopPropagation(); onClick(); }}>{children}</button>;
}
