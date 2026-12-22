import { t } from "../../locales/use-locale.js";

/** Pure helpers for rendering bot replies: table repair, streaming blocks, direction, links, inline tokens, CSV. */

/** Stands in for a `<br>` inside a table cell until the inline pass turns it into a line break. */
export const CELL_BREAK = "\u2063";

const FENCE = /^ {0,3}(`{3,}|~{3,})/;
const TABLE_ROW = /^\s*\|.*\|\s*$|^\s*[^|\s].*\|.*$/;
const SEPARATOR_CELL = /^\s*:?-{1,}:?\s*$/;

function splitRow(line: string): string[] {
  let body = line.trim();
  if (body.startsWith("|")) body = body.slice(1);
  if (body.endsWith("|") && !body.endsWith("\\|")) body = body.slice(0, -1);
  const cells: string[] = [];
  let current = "";
  let code = false;
  for (let index = 0; index < body.length; index++) {
    const char = body[index]!;
    if (char === "\\" && body[index + 1] === "|") { current += "\\|"; index++; continue; }
    if (char === "`") code = !code;
    if (char === "|" && !code) { cells.push(current.trim()); current = ""; continue; }
    current += char;
  }
  cells.push(current.trim());
  return cells;
}

function isSeparator(line: string): boolean {
  if (!line.includes("-")) return false;
  const cells = splitRow(line);
  return cells.length > 0 && cells.every((cell) => SEPARATOR_CELL.test(cell));
}

function joinRow(cells: string[]): string {
  return `| ${cells.join(" | ")} |`;
}

/**
 * Repairs the tables models often break: adds a missing separator row, pads or trims ragged rows to
 * the header's width, and keeps `<br>` in cells as line breaks. Text outside tables and code fences
 * is unchanged.
 */
export function repairTables(markdown: string): string {
  const lines = markdown.split("\n");
  const out: string[] = [];
  let fence: string | null = null;
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index]!;
    const open = FENCE.exec(line);
    if (fence) {
      out.push(line);
      if (open && open[1]!.startsWith(fence[0]!) && open[1]!.length >= fence.length && line.trim() === open[1]) fence = null;
      continue;
    }
    if (open) { fence = open[1]!; out.push(line); continue; }
    const looksLikeRow = line.trim().startsWith("|") && line.trim().length > 1 && splitRow(line).length >= 2;
    if (!looksLikeRow) { out.push(line); continue; }
    const block: string[] = [];
    while (index < lines.length && TABLE_ROW.test(lines[index]!) && lines[index]!.trim() !== "" && !FENCE.test(lines[index]!)) {
      block.push(lines[index]!);
      index++;
    }
    index--;
    if (block.length < 2) { out.push(...block); continue; }
    if (out.length && out[out.length - 1]!.trim() !== "") out.push("");
    const header = splitRow(block[0]!);
    const width = header.length;
    const body = isSeparator(block[1]!) ? block.slice(2) : block.slice(1);
    const separator = isSeparator(block[1]!) ? splitRow(block[1]!) : [];
    const fixedSeparator = Array.from({ length: width }, (_, cell) => separator[cell] ?? "---");
    out.push(joinRow(header.map(cellText)), joinRow(fixedSeparator));
    for (const row of body) {
      const cells = splitRow(row).map(cellText);
      const fitted = cells.length > width ? [...cells.slice(0, width - 1), cells.slice(width - 1).join(" ")] : cells;
      while (fitted.length < width) fitted.push("");
      out.push(joinRow(fitted));
    }
  }
  return out.join("\n");
}

function cellText(cell: string): string {
  return cell.replace(/<br\s*\/?>/gi, CELL_BREAK);
}

/**
 * Splits a reply into top-level blocks at blank lines outside code fences, math blocks, lists and
 * tables, so finished blocks can be parsed once while the reply streams. `open` is the unterminated
 * code fence at the end, if any.
 */
export function splitBlocks(markdown: string): { blocks: string[]; open: { language: string; code: string } | null } {
  const lines = markdown.split("\n");
  const blocks: string[] = [];
  let current: string[] = [];
  let fence: string | null = null;
  let fenceStart = -1;
  let math = false;
  const flush = () => { if (current.some((line) => line.trim())) blocks.push(current.join("\n")); current = []; };
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index]!;
    const open = FENCE.exec(line);
    if (fence) {
      current.push(line);
      if (open && open[1]!.startsWith(fence[0]!) && open[1]!.length >= fence.length && line.trim() === open[1]) fence = null;
      continue;
    }
    if (open) { fence = open[1]!; fenceStart = current.length; current.push(line); continue; }
    if (line.trim() === "$$") { math = !math; current.push(line); continue; }
    if (!math && line.trim() === "") {
      const next = lines.slice(index + 1).find((entry) => entry.trim() !== "");
      const continues = next !== undefined && (/^\s{2,}\S/.test(next) || /^\s*([-*+]|\d+[.)])\s/.test(next) && /^\s*([-*+]|\d+[.)])\s/.test(current.find((entry) => entry.trim()) ?? ""));
      if (!continues) { flush(); continue; }
    }
    current.push(line);
  }
  if (fence) {
    const before = current.slice(0, fenceStart);
    const fenced = current.slice(fenceStart);
    current = before;
    flush();
    const language = fenced[0]!.replace(FENCE, "").trim().split(/\s+/)[0] ?? "";
    return { blocks, open: { language, code: fenced.slice(1).join("\n") } };
  }
  flush();
  return { blocks, open: null };
}

const RTL = /[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF]/gu;
const LTR = /[A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u04FF\u0900-\u0DFF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]/gu;

/** "rtl" when most letters are from right-to-left scripts, "ltr" when most are not, undefined without letters. */
export function textDirection(text: string): "rtl" | "ltr" | undefined {
  const rtl = text.match(RTL)?.length ?? 0;
  const ltr = text.match(LTR)?.length ?? 0;
  if (!rtl && !ltr) return undefined;
  return rtl > ltr ? "rtl" : "ltr";
}

/** What a link hover card shows: a kind ("Pull request 12"), a place (owner/repo or host) and a path. */
export interface LinkSummary { title: string; place: string; detail: string }

/** Summarizes a link statically: GitHub pull requests, issues, commits and repositories, else host and path. */
export function summarizeLink(href: string): LinkSummary | null {
  let url: URL;
  try { url = new URL(href); } catch { return null; }
  const path = decodeURIComponent(url.pathname).replace(/\/+$/, "");
  if (url.hostname === "github.com" || url.hostname === "www.github.com") {
    const [owner, repo, kind, id] = path.split("/").filter(Boolean);
    if (owner && repo) {
      const place = `${owner}/${repo}`;
      if (kind === "pull" && id && /^\d+$/.test(id)) return { title: t("chatui.link.pull", { id }), place, detail: "GitHub" };
      // An issues URL can name a pull request too (GitHub redirects); `githubRef` asks GitHub which it is.
      if (kind === "issues" && id && /^\d+$/.test(id)) return { title: `#${id}`, place, detail: "GitHub" };
      if (kind === "commit" && id && /^[0-9a-f]{7,40}$/i.test(id)) return { title: t("chatui.link.commit", { id: id.slice(0, 7) }), place, detail: "GitHub" };
      if (!kind) return { title: t("chatui.link.repository"), place, detail: "GitHub" };
    }
  }
  return { title: url.hostname.replace(/^www\./, ""), place: url.hostname, detail: `${path || "/"}${url.search}` };
}

/** The `owner/repo` and number of a GitHub issue or pull request link, or null. */
export function githubRefOf(href: string): { owner: string; repo: string; number: number; kind: "issues" | "pull" } | null {
  let url: URL;
  try { url = new URL(href); } catch { return null; }
  if (url.protocol !== "https:" || (url.hostname !== "github.com" && url.hostname !== "www.github.com")) return null;
  const match = /^\/([A-Za-z0-9][A-Za-z0-9-]{0,38})\/([A-Za-z0-9._-]{1,100})\/(issues|pull)\/(\d{1,9})\/?$/.exec(url.pathname);
  if (!match || match[2] === "." || match[2] === "..") return null;
  return { owner: match[1]!, repo: match[2]!, kind: match[3] as "issues" | "pull", number: Number(match[4]) };
}

/** The app-settings link scheme: `exp-code://settings/<section>` opens Settings at that section. */
export const SETTINGS_LINK = /^exp-code:\/\/settings\/([a-z0-9][a-z0-9-]{0,40})\/?$/i;

/** The section of an app-settings link (lower case), or null when `href` is not one. */
export function settingsLinkSection(href: string): string | null {
  return SETTINGS_LINK.exec(href.trim())?.[1]?.toLowerCase() ?? null;
}

/**
 * The Settings section a link names: a built-in section, or a Crew section by its feature id
 * (`exp-code://settings/schedules` opens `crew-schedules`). Null when no such section exists.
 */
export function resolveSettingsSection(section: string, builtIn: readonly string[], extra: readonly string[]): string | null {
  if (builtIn.includes(section) || extra.includes(section)) return section;
  return extra.includes(`crew-${section}`) ? `crew-${section}` : null;
}

/** A piece of reply text the inline pass turns into something richer. */
export type InlineToken =
  | { kind: "text"; value: string }
  | { kind: "break" }
  | { kind: "spoiler"; value: string }
  | { kind: "mention"; value: string }
  | { kind: "link"; value: string; href: string }
  | { kind: "sha"; value: string }
  | { kind: "path"; value: string; path: string };

const PATH_BODY = String.raw`(?:~|\.{1,2})?\/(?:[\w.@+-]+\/)*[\w.@+-]+|[A-Za-z]:\\(?:[\w.@ +-]+\\)*[\w.@+-]+|(?:[\w@+-][\w.@+-]*\/)+[\w@+-][\w.@+-]*\.[A-Za-z0-9]{1,8}`;
const PATH = new RegExp(String.raw`^(?:${PATH_BODY})(?::\d+(?::\d+)?)?$`);
const ABSOLUTE_ROOTS = /^(?:~\/|\/(?:Users|home|tmp|var|private|opt|etc|usr|Volumes|mnt|srv|workspace|workspaces)\/|[A-Za-z]:\\)/;

/** The file path in `text` (without a trailing `:line`), when the whole text is one local path. */
export function localPath(text: string): string | null {
  const value = text.trim();
  if (!value || value.length > 400 || /^[a-z][a-z0-9+.-]*:\/\//i.test(value) || !PATH.test(value)) return null;
  const path = value.replace(/(?::\d+){1,2}$/, "");
  if (path.startsWith("/") || path.startsWith("~") || /^[A-Za-z]:\\/.test(path)) return ABSOLUTE_ROOTS.test(path) ? path : null;
  if (path.startsWith("./") || path.startsWith("../")) return path;
  // Relative paths need a file extension that is not a version or a domain-like name.
  const last = path.split("/").pop() ?? "";
  if (!/\.[A-Za-z][A-Za-z0-9]{0,7}$/.test(last) || /^\d/.test(path) || /\.(?:com|org|net|io|dev|ai)$/i.test(path.split("/")[0]!)) return null;
  return path;
}

/**
 * A bare file name in inline code (`notes.md`, `run.sh`): linked like a path, since a reply names
 * the files of its own folder this way. Versions, domains and numbers are left alone.
 */
export function bareFileName(text: string): string | null {
  const value = text.trim();
  if (value.length > 200 || !/^[A-Za-z_@+-][\w.@+-]*\.[A-Za-z][A-Za-z0-9]{0,7}$/.test(value)) return null;
  if (/\.(?:com|org|net|io|dev|ai|app|co|gov|edu)$/i.test(value) || /^v?\d/.test(value)) return null;
  return value;
}

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Splits plain reply text into tokens: `||spoilers||`, `@mentions` of known bots, GitHub refs
 * (`owner/repo#12`, `owner/repo@sha`), full commit SHAs, local file paths and cell breaks.
 */
export function tokenizeInline(text: string, options: { botNames?: string[]; paths?: boolean } = {}): InlineToken[] {
  const names = [...new Set((options.botNames ?? []).map((name) => name.trim()).filter(Boolean))].sort((a, b) => b.length - a.length);
  const parts = [
    String.raw`(?<spoiler>\|\|(?=\S)(?:(?!\|\|).)+?\|\|)`,
    names.length ? String.raw`(?<mention>(?<![\w@])@(?:${names.map(escapeRegex).join("|")})(?![\w-]))` : "",
    String.raw`(?<ghref>(?<![\w/.-])[A-Za-z0-9][\w.-]*\/[A-Za-z0-9._-]+(?:#\d+|@[0-9a-f]{7,40})(?![\w]))`,
    String.raw`(?<sha>(?<![\w/])[0-9a-f]{40}(?![\w]))`,
    options.paths ? String.raw`(?<path>(?<![\w/.~@:-])(?:${PATH_BODY})(?::\d+(?::\d+)?)?(?![\w/]))` : "",
    `(?<br>${CELL_BREAK})`,
  ].filter(Boolean);
  const pattern = new RegExp(parts.join("|"), "giu");
  const tokens: InlineToken[] = [];
  let last = 0;
  const pushText = (value: string) => {
    if (!value) return;
    const previous = tokens[tokens.length - 1];
    if (previous?.kind === "text") previous.value += value;
    else tokens.push({ kind: "text", value });
  };
  for (const match of text.matchAll(pattern)) {
    const groups = match.groups ?? {};
    const value = match[0];
    const start = match.index ?? 0;
    let token: InlineToken | null = null;
    if (groups.spoiler) token = { kind: "spoiler", value: value.slice(2, -2) };
    else if (groups.mention) token = { kind: "mention", value: value.slice(1) };
    else if (groups.ghref) {
      const ref = /^([^/]+)\/([^#@]+)(?:#(\d+)|@([0-9a-f]+))$/i.exec(value);
      if (ref) token = { kind: "link", value, href: ref[3] ? `https://github.com/${ref[1]}/${ref[2]}/issues/${ref[3]}` : `https://github.com/${ref[1]}/${ref[2]}/commit/${ref[4]}` };
    } else if (groups.sha) token = /[a-f]/i.test(value) && /\d/.test(value) ? { kind: "sha", value } : null;
    else if (groups.path) {
      const trimmed = value.replace(/[.,;:]+$/, "");
      const path = localPath(trimmed);
      if (path) {
        pushText(text.slice(last, start));
        tokens.push({ kind: "path", value: trimmed, path });
        last = start + trimmed.length;
        continue;
      }
    } else if (groups.br !== undefined) token = { kind: "break" };
    if (!token) continue;
    pushText(text.slice(last, start));
    tokens.push(token);
    last = start + value.length;
  }
  pushText(text.slice(last));
  return tokens;
}

/** Rows as CSV (RFC 4180 quoting). */
export function toCsv(rows: string[][]): string {
  return rows.map((row) => row.map((cell) => /[",\n\r]/.test(cell) ? `"${cell.replace(/"/g, '""')}"` : cell).join(",")).join("\n");
}

/** Sort compare for table cells: numbers by value (ignoring commas, % and currency), else text. */
export function compareCells(a: string, b: string): number {
  const number = (value: string) => {
    const cleaned = value.replace(/[,$%\s]|credits?/gi, "");
    return cleaned !== "" && /^[-+]?\d*\.?\d+(e[-+]?\d+)?$/i.test(cleaned) ? Number(cleaned) : null;
  };
  const left = number(a);
  const right = number(b);
  if (left !== null && right !== null) return left - right;
  if (left !== null) return -1;
  if (right !== null) return 1;
  return a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" });
}

/**
 * Escapes `$` signs that read as money ("$5") so math parsing leaves them alone. Code spans,
 * code fences and `$$` are untouched.
 */
export function escapeCurrency(markdown: string): string {
  let fence: string | null = null;
  return markdown.split("\n").map((line) => {
    const open = FENCE.exec(line);
    if (fence) {
      if (open && open[1]!.startsWith(fence[0]!) && line.trim() === open[1]) fence = null;
      return line;
    }
    if (open) { fence = open[1]!; return line; }
    return line.split(/(`+[^`]*`+)/).map((part, index) => index % 2 ? part : part.replace(/(^|[^\\$])\$(?=\d)/g, "$1\\$")).join("");
  }).join("\n");
}
