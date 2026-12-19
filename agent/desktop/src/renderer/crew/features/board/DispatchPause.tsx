import { useT } from "../../locales/use-locale.js";
import { useBoardSettings } from "./state.js";

/** Why automatic starts wait (the app's spend limit, or no credits left), as one line; nothing while they may go. */
export function DispatchPauseNote({ compact = false }: { compact?: boolean }) {
  const t = useT();
  const pause = useBoardSettings()?.dispatchPause ?? null;
  if (!pause) return null;
  if (compact) return <span data-tone="waiting">{t("notices.dispatch.short")}</span>;
  const until = pause.until ? new Date(pause.until).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : null;
  const text = pause.reason === "credits" ? t("notices.dispatch.credits") : until ? t("notices.dispatch.appCap", { when: until }) : t("notices.dispatch.appCapNoDate");
  return <p className="crew-page-notice" role="status">{text}</p>;
}
