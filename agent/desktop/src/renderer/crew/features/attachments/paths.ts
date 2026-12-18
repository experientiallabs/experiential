import { localPath, tokenizeInline } from "../../chat/markdown/text.js";

/** At most this many paths of one reply are looked up. */
export const MAX_NAMED = 24;
/** `out/frames/`: a folder, written with its slash. */
const FOLDER = /^(?!\d)[\w@+-][\w.@+-]*(?:\/[\w.@+-]+)*\/$/;
/** `notes.md`: one file name with an extension that is not a web domain. */
const FILE_NAME = /^(?!\d)[\w@+-][\w.@+-]*\.(?!(?:com|org|net|io|dev|ai)$)[A-Za-z][A-Za-z0-9]{0,7}$/;

/**
 * The local paths a reply names, in reading order, each once: file paths in its text, in
 * `inline code` (a folder as `out/frames/`) and as Markdown link or picture targets. Web
 * addresses and fenced code are left out.
 */
export function namedPaths(text: string): string[] {
  const named: { at: number; path: string }[] = [];
  const add = (at: number, value: string | null | undefined) => {
    const path = value?.trim().replace(/(?::\d+){1,2}$/, "").replace(/^\.\//, "");
    if (path) named.push({ at, path });
  };
  // Blanked parts keep their length, so every match keeps its place in the reply.
  const blank = (value: string, pattern: RegExp) => value.replace(pattern, (match) => " ".repeat(match.length));
  const prose = blank(text, /```[\s\S]*?(```|$)/g);
  for (const match of prose.matchAll(/!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)/g)) {
    let target = match[1]!;
    try { target = decodeURI(target); } catch { /* kept as written */ }
    if (!/^[a-z][a-z0-9+.-]*:/i.test(target) && !target.startsWith("#")) add(match.index, localPath(target) ?? (target.endsWith("/") ? target : null));
  }
  const plain = blank(prose, /!?\[[^\]]*\]\([^)]*\)/g);
  for (const match of plain.matchAll(/`([^`\n]+)`/g)) {
    const code = match[1]!.trim();
    add(match.index, localPath(code) ?? (FOLDER.test(code) || FILE_NAME.test(code) ? code : null));
  }
  const words = blank(plain, /`[^`\n]+`/g);
  let cursor = 0;
  for (const token of tokenizeInline(words, { paths: true })) {
    if (token.kind !== "path") continue;
    const at = words.indexOf(token.value, cursor);
    cursor = at < 0 ? cursor : at + token.value.length;
    add(at < 0 ? cursor : at, token.value);
  }
  const found: string[] = [];
  for (const { path } of named.sort((a, b) => a.at - b.at)) if (!found.includes(path) && found.length < MAX_NAMED) found.push(path);
  return found;
}
