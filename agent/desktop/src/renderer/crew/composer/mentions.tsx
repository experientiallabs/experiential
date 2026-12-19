import type { ReactNode } from "react";

/**
 * The one look for a mention of a chat's bots ("@Nova", "@nova", "@all"): the message box highlights
 * it under the field, and a sent message draws it the same way. Matched as the host reads mentions
 * (crew-mentions.ts): any case, at a word boundary, longest spelling first, never inside a longer
 * name. Null when the chat has no one to mention.
 */
export function mentionPattern(spellings: readonly string[]): RegExp | null {
  const names = [...new Set(spellings.map((spelling) => spelling.trim()).filter(Boolean))];
  if (!names.length) return null;
  const alternatives = [...names, "everyone", "all", "here"].sort((a, b) => b.length - a.length).map((name) => name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
  return new RegExp(`(?<![\\p{L}\\p{N}_@.])(@(?:${alternatives}))(?![\\p{L}\\p{N}_-])`, "iu");
}

/** Text with each mention as an accent mark, as the message box shows it. */
export function withMentions(text: string, pattern: RegExp | null): ReactNode {
  if (!pattern || !pattern.test(text)) return text;
  return text.split(pattern).map((part, at) => at % 2 ? <mark key={at} className="crew-mention">{part}</mark> : part);
}
