import type { UpdateStatus } from "../../../../main/crew-features/updates/types.js";
import type { t as translate } from "../../locales/use-locale.js";

/** The one-line state of the updater, as the Updates section shows it. */
export function stateLine(status: UpdateStatus, t: typeof translate): string {
  const version = status.latest?.version ?? "";
  switch (status.phase) {
    case "checking": return t("updates.checking");
    case "up-to-date": return t("updates.upToDate");
    case "available": return t("updates.available", { version });
    case "downloading": return status.progress === null ? t("updates.downloadingPlain", { version }) : t("updates.downloading", { version, percent: String(Math.floor(status.progress * 100)) });
    case "ready": return t("updates.ready", { version });
    case "installing": return t("updates.installing", { version });
    case "opened": return status.kind === "deb" ? t("updates.openedDeb") : t("updates.openedDmg");
    case "error": return status.problem ? t(status.problem.key) : t("updates.error.check");
    case "idle": return status.kind ? t("updates.idle") : t("updates.unsupported");
  }
}

/** The release date in the window's language, or an empty string. */
export function releaseDate(at: string | null, locale: string): string {
  if (!at) return "";
  const date = new Date(at);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat(locale === "pt-br" ? "pt-BR" : locale, { year: "numeric", month: "short", day: "numeric" }).format(date);
}
