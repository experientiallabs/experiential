import { useState } from "react";
import { useT } from "../../locales/use-locale.js";

const MAX_CHARS = 280;
const MAX_LINES = 6;

/** Whether `text` is long enough to fold (over 280 characters or 6 lines, unless other limits are given). */
export function isLong(text: string, maxChars = MAX_CHARS, maxLines = MAX_LINES): boolean {
  return text.length > maxChars || text.split("\n").length > maxLines;
}

/** The folded preview: the first lines, cut at a word near the character limit. */
export function foldText(text: string, maxChars = MAX_CHARS, maxLines = MAX_LINES): string {
  const lines = text.split("\n").slice(0, maxLines).join("\n");
  if (lines.length <= maxChars) return lines === text ? text : `${lines.trimEnd()}...`;
  const cut = lines.slice(0, maxChars);
  const space = cut.lastIndexOf(" ");
  return `${(space > maxChars * 0.6 ? cut.slice(0, space) : cut).trimEnd()}...`;
}

/** Long plain text folded to a preview with "Show more" / "Show less". */
export function Expandable({ text, className, maxChars = MAX_CHARS, maxLines = MAX_LINES }: { text: string; className?: string; maxChars?: number; maxLines?: number }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const long = isLong(text, maxChars, maxLines);
  return <div className={className}>
    <div className="md-expandable-text" dir="auto">{long && !open ? foldText(text, maxChars, maxLines) : text}</div>
    {long && <button type="button" className="md-link-button" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? t("chatui.message.showLess") : t("chatui.question.showMore")}</button>}
  </div>;
}
