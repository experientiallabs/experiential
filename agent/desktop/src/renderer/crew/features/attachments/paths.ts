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
  const found: string[] = [];
  const add = (value: string | null | undefined) => {
    const path = value?.trim().replace(/(?::\d+){1,2}$/, "").replace(/^\.\//, "");
    if (path && !found.includes(path) && found.length < MAX_NAMED) found.push(path);
  };
  const prose = text.replace(/```[\s\S]*?(```|$)/g, " ");
  for (const match of prose.matchAll(/!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)/g)) {
    const target = decodeURI(match[1]!);
    if (!/^[a-z][a-z0-9+.-]*:/i.test(target) && !target.startsWith("#")) add(localPath(target) ?? (target.endsWith("/") ? target : null));
  }
  const plain = prose.replace(/!?\[[^\]]*\]\([^)]*\)/g, " ");
  for (const match of plain.matchAll(/`([^`\n]+)`/g)) {
    const code = match[1]!.trim();
    add(localPath(code) ?? (FOLDER.test(code) || FILE_NAME.test(code) ? code : null));
  }
  for (const token of tokenizeInline(plain.replace(/`[^`\n]+`/g, " "), { paths: true })) if (token.kind === "path") add(token.value);
  return found;
}
