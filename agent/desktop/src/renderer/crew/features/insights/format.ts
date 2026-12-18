import { currentLocale } from "../../locales/use-locale.js";

const intlLocale = () => currentLocale() === "pt-br" ? "pt-BR" : currentLocale();

/** A duration in the window's language: "0.4 s", "12 s", "3 min", "1.2 h". */
export function formatDuration(ms: number): string {
  const seconds = Math.max(0, ms) / 1000;
  const [value, unit] = seconds < 60 ? [seconds, "second"] : seconds < 3600 ? [seconds / 60, "minute"] : [seconds / 3600, "hour"];
  return new Intl.NumberFormat(intlLocale(), { style: "unit", unit, unitDisplay: "short", maximumFractionDigits: value < 10 ? 1 : 0 }).format(value);
}

/** Token counts, compact above ten thousand: "840", "12K", "1.4M". */
export function formatTokens(value: number): string {
  return new Intl.NumberFormat(intlLocale(), value >= 10_000 ? { notation: "compact", maximumFractionDigits: 1 } : { maximumFractionDigits: 0 }).format(value);
}

/** Bytes as people read them: "340 MB", "1.2 GB". */
export function formatBytes(bytes: number): string {
  const units = ["byte", "kilobyte", "megabyte", "gigabyte", "terabyte"] as const;
  let value = Math.max(0, bytes), index = 0;
  while (value >= 1000 && index < units.length - 1) { value /= 1000; index += 1; }
  return new Intl.NumberFormat(intlLocale(), { style: "unit", unit: units[index], unitDisplay: "short", maximumFractionDigits: value < 10 && index > 0 ? 1 : 0 }).format(value);
}

/** A short local date: "Dec 12". */
export function formatDay(at: number): string {
  return new Intl.DateTimeFormat(intlLocale(), { month: "short", day: "numeric" }).format(at);
}

/** A local time of day, with the date when it is not today. */
export function formatMoment(at: number): string {
  const date = new Date(at), now = new Date();
  return new Intl.DateTimeFormat(intlLocale(), date.toDateString() === now.toDateString()
    ? { hour: "numeric", minute: "2-digit" } : { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(date);
}

/** A whole percent, with the edges kept honest: "<1%", ">99%". */
export function formatPercent(percent: number): string {
  if (percent > 0 && percent < 1) return "<1%";
  if (percent > 99 && percent < 100) return ">99%";
  return new Intl.NumberFormat(intlLocale(), { style: "percent", maximumFractionDigits: 0 }).format(percent / 100);
}
