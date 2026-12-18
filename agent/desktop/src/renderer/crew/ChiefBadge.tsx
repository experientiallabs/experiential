import { Crown } from "lucide-react";
import { useT } from "./locales/use-locale.js";

/**
 * The Chief of Staff's crown. On an avatar it sits in the bottom-right corner, so its parent must be
 * positioned (`position: relative`); `inline` places it in a line of text instead.
 */
export function ChiefBadge({ size = 14, inline = false }: { size?: number; inline?: boolean }) {
  const t = useT();
  return <span className="crew-chief-badge" data-inline={inline ? "" : undefined} role="img" aria-label={t("shellui.chief.title")} title={t("shellui.chief.title")}
    style={{ width: size, height: size }}>
    <Crown size={Math.round(size * 0.68)} strokeWidth={2.25} aria-hidden="true" />
  </span>;
}

/** "Chief of Staff" as plain muted text, beside a name. */
export function ChiefLabel() {
  const t = useT();
  return <span className="crew-chief-label">{t("shellui.chief.title")}</span>;
}
