import { englishUiWords, useUiText, type UiWords } from "./text.js";

/** One credit is one US cent: the unit the platform shows customers. Never show dollars. */
export const CREDITS_PER_USD = 100;

export function creditsFromUsd(usd: number): number { return usd * CREDITS_PER_USD; }

function locale(): string | undefined {
  return typeof document !== "undefined" && document.documentElement.lang ? document.documentElement.lang : undefined;
}

/** A credit amount as people read it: two decimals below 10, one below 1,000, whole above; grouped; "<0.01" for dust. */
export function formatCredits(credits: number, lang = locale()): string {
  if (credits > 0 && credits < 0.01) return `<${(0.01).toLocaleString(lang)}`;
  const digits = Math.abs(credits) < 10 ? 2 : Math.abs(credits) < 1000 ? 1 : 0;
  return new Intl.NumberFormat(lang, { maximumFractionDigits: digits, minimumFractionDigits: 0 }).format(credits);
}

/** "1 credit", "2,000 credits", in the words of `words` (English by default). */
export function creditsLabel(credits: number, lang = locale(), words: UiWords = englishUiWords): string {
  return words.credits(formatCredits(credits, lang), credits);
}

/**
 * A credit figure, tabular so columns line up. Pass `credits`, or `usd` straight from a cost field
 * (converted here, so no caller ever prints dollars). `unit={false}` drops the word in tight columns.
 */
export function Credits({ credits, usd, unit = true, className }: { credits?: number; usd?: number; unit?: boolean; className?: string }) {
  const words = useUiText();
  const value = credits ?? creditsFromUsd(usd ?? 0);
  return <span className={["ui-credits", className].filter(Boolean).join(" ")}>{unit ? creditsLabel(value, locale(), words) : formatCredits(value)}</span>;
}
