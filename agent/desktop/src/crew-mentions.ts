/**
 * @mentions in Crew messages, shared by the host (who answers) and the renderer (the @ menu and the
 * "→ addressees" line). Pure: no Node or DOM.
 */

/** Something a message can tag: a bot, or a group of bots (a department). */
export interface MentionTarget {
  id: string;
  name: string;
  /** Other spellings that reach it, such as a bot's agent name ("launch-lead"). */
  aliases?: readonly string[];
  /** For a group: the bots it tags. A bot target tags itself. */
  botIds?: readonly string[];
}

export interface MentionResult {
  /** Bots tagged, in the order the message first names them. */
  botIds: string[];
  /** `@everyone` / `@all` / `@here` was used (and no target of that name exists). */
  everyone: boolean;
  /** Names that several targets share, so the message reaches none of them. */
  ambiguous: { name: string; ids: string[] }[];
  /** `@words` that tag nothing known, without the @. */
  unknown: string[];
}

const EVERYONE = new Set(["everyone", "all", "here"]);
/** Characters that continue a name: `@Nova` does not match inside `@Novak`. */
const CONTINUES = /[\p{L}\p{N}_-]/u;
const BOUNDARY = /[\p{L}\p{N}_@.]/u;

/** A message without code, inline code, block quotes and quoted text: mentions there are not addresses. */
export function addressableText(text: string): string {
  return text
    .replace(/```[\s\S]*?(?:```|$)/g, " ")
    .replace(/`[^`\n]*`/g, " ")
    .replace(/^\s*>.*$/gm, " ")
    .replace(/"[^"\n]*"|“[^”\n]*”/g, " ");
}

function fold(value: string): string { return value.normalize("NFKC").toLocaleLowerCase(); }

/**
 * Parses `@Name` mentions: case-insensitive, at a word boundary, longest name first, a name followed
 * by a name character does not match. Text inside code and quotes is ignored.
 */
export function parseMentions(text: string, targets: readonly MentionTarget[]): MentionResult {
  const source = addressableText(text);
  const folded = fold(source);
  // Every spelling of every target, longest first, so "@Launch Team" beats "@Launch".
  const spellings = targets.flatMap((target) => [target.name, ...(target.aliases ?? [])]
    .filter((spelling) => spelling.trim()).map((spelling) => ({ spelling: fold(spelling.trim()), target })))
    .sort((a, b) => b.spelling.length - a.spelling.length);
  const result: MentionResult = { botIds: [], everyone: false, ambiguous: [], unknown: [] };
  const add = (ids: readonly string[]) => { for (const id of ids) if (!result.botIds.includes(id)) result.botIds.push(id); };
  for (let at = folded.indexOf("@"); at >= 0; at = folded.indexOf("@", at + 1)) {
    if (at > 0 && BOUNDARY.test(source[at - 1]!)) continue;
    const rest = folded.slice(at + 1);
    const ends = (length: number) => length === rest.length || !CONTINUES.test(rest[length]!);
    const longest = spellings.find(({ spelling }) => rest.startsWith(spelling) && ends(spelling.length));
    if (longest) {
      const matches = [...new Set(spellings.filter(({ spelling }) => spelling === longest.spelling).map(({ target }) => target))];
      if (matches.length > 1) {
        if (!result.ambiguous.some((entry) => entry.name === longest.spelling)) result.ambiguous.push({ name: source.slice(at + 1, at + 1 + longest.spelling.length), ids: matches.map((target) => target.id) });
      } else add(matches[0]!.botIds ?? [matches[0]!.id]);
      continue;
    }
    const word = /^[\p{L}\p{N}_-]+/u.exec(rest)?.[0];
    if (!word) continue;
    if (EVERYONE.has(word)) result.everyone = true;
    else if (!result.unknown.includes(word)) result.unknown.push(word);
  }
  return result;
}

/** The `@word` being typed at the caret, for the @ menu: where it starts and what follows the @. */
export function mentionQuery(text: string, caret: number): { start: number; query: string } | null {
  const before = text.slice(0, caret);
  const at = before.lastIndexOf("@");
  if (at < 0 || (at > 0 && BOUNDARY.test(before[at - 1]!))) return null;
  const query = before.slice(at + 1);
  // A query may hold one space ("Launch te"), never a line break or a second space in a row.
  if (/[\n\r]|\s\s/.test(query) || query.length > 40) return null;
  return { start: at, query };
}

/** Targets matching a typed query: names that start with it first, then names containing it. */
export function mentionMatches<T extends MentionTarget>(targets: readonly T[], query: string): T[] {
  const wanted = fold(query.trim());
  if (!wanted) return [...targets];
  const spells = (target: T) => [target.name, ...(target.aliases ?? [])].map(fold);
  const starts = targets.filter((target) => spells(target).some((spelling) => spelling.startsWith(wanted)));
  const contains = targets.filter((target) => !starts.includes(target) && spells(target).some((spelling) => spelling.includes(wanted)));
  return [...starts, ...contains];
}
