/**
 * The readable text of an HTML page, as light Markdown, for `web_fetch`.
 *
 * A small, forgiving tokenizer (no DOM): scripts, styles, navigation chrome and hidden elements
 * are dropped; headings, paragraphs, list items, table rows, links and code blocks are kept. When
 * the page marks its main content (`<main>`, `<article>`, `role="main"`) and that holds enough
 * text, only the main content is returned, so a docs site's sidebar does not bury the page.
 */

export interface PageText {
  title?: string;
  /** The page's own summary (`<meta name="description">`), when it has one. */
  description?: string;
  text: string;
}

/** Elements whose whole subtree is never page text. */
const SKIPPED = new Set([
  "script", "style", "noscript", "template", "svg", "math", "iframe", "object", "embed", "canvas",
  "select", "button", "form", "dialog", "head"
]);
/** Page chrome: dropped outside the main content, kept inside it (an article's own header). */
const CHROME = new Set(["nav", "footer", "header", "aside"]);
/** Elements whose content is raw text up to their own end tag. */
const RAW_TEXT = new Set(["script", "style", "textarea", "title", "xmp", "noscript", "template"]);
const VOID = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"]);
const BLOCK = new Set([
  "p", "div", "section", "article", "main", "header", "footer", "aside", "nav", "ul", "ol", "dl", "dt", "dd",
  "table", "thead", "tbody", "tfoot", "blockquote", "figure", "figcaption", "details", "summary", "address", "center", "fieldset", "caption"
]);
/** Block elements that end a paragraph (separated by a blank line rather than a line break). */
const PARAGRAPH = new Set(["p", "ul", "ol", "dl", "table", "blockquote", "figure", "details", "section", "article", "main"]);
const HEADING = /^h([1-6])$/;
/**
 * Class or id words that mark boilerplate (menus, sidebars, banners, share bars), dropped even
 * inside the main content, as readability-style extractors do. Never applied to the page's
 * own main, article or body elements.
 */
const BOILERPLATE =
  /(?:^|[\s_-])(?:sidebar|menu|dropdown|popover|popup|modal|breadcrumbs?|pagination|pager|cookies?|gdpr|consent|banner|advert|ads|sponsor|social|share|related|comments?|newsletter|subscribe|navbox|toc|noprint|skip-link|navbar|navigation)(?:[\s_-]|$)/i;
const NEVER_BOILERPLATE = new Set(["html", "body", "main", "article"]);

/** Text in the main region worth preferring over the whole page. */
const MAIN_MIN_CHARS = 200;

const NAMED_ENTITIES: Record<string, string> = {
  amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " ", ensp: " ", emsp: " ", thinsp: " ",
  copy: "\u00a9", reg: "\u00ae", trade: "\u2122", hellip: "\u2026", mdash: "\u2014", ndash: "\u2013",
  lsquo: "\u2018", rsquo: "\u2019", ldquo: "\u201c", rdquo: "\u201d", laquo: "\u00ab", raquo: "\u00bb",
  middot: "\u00b7", bull: "\u2022", times: "\u00d7", divide: "\u00f7", deg: "\u00b0", euro: "\u20ac",
  pound: "\u00a3", yen: "\u00a5", cent: "\u00a2", sect: "\u00a7", para: "\u00b6", shy: "", zwj: "", zwnj: "",
  larr: "\u2190", rarr: "\u2192", uarr: "\u2191", darr: "\u2193", check: "\u2713", plusmn: "\u00b1", micro: "\u00b5"
};

/** Decode character references in a run of text. */
export function decodeEntities(text: string): string {
  if (!text.includes("&")) return text;
  return text.replace(/&(#[xX][0-9a-fA-F]{1,6}|#[0-9]{1,7}|[a-zA-Z][a-zA-Z0-9]{1,31});?/g, (match, entity: string) => {
    if (entity.startsWith("#")) {
      const code = entity[1] === "x" || entity[1] === "X" ? Number.parseInt(entity.slice(2), 16) : Number.parseInt(entity.slice(1), 10);
      return Number.isInteger(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match;
    }
    return NAMED_ENTITIES[entity] ?? NAMED_ENTITIES[entity.toLowerCase()] ?? match;
  });
}

/** Attributes of a start tag (names lower-cased, values decoded). */
export function parseAttributes(source: string): Map<string, string> {
  const attributes = new Map<string, string>();
  const pattern = /([^\s"'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  for (const match of source.matchAll(pattern)) {
    const name = match[1]!.toLowerCase();
    if (!attributes.has(name)) attributes.set(name, decodeEntities(match[2] ?? match[3] ?? match[4] ?? ""));
  }
  return attributes;
}

/** An absolute http(s) link target, or undefined for in-page anchors, scripts and bad URLs. */
function linkTarget(href: string | undefined, base: string | undefined): string | undefined {
  if (href === undefined || href.trim() === "" || href.startsWith("#")) return undefined;
  try {
    const url = new URL(href.trim(), base);
    return url.protocol === "http:" || url.protocol === "https:" || url.protocol === "mailto:" ? url.href : undefined;
  } catch {
    return undefined;
  }
}

/** A code block's language from its class (`language-ts`, `lang-py`) or `data-language`. */
function languageOf(attributes: Map<string, string>): string {
  const explicit = attributes.get("data-language")?.trim();
  if (explicit && /^[\w+#.-]{1,20}$/.test(explicit)) return explicit;
  return /(?:^|\s)(?:language|lang)-([\w+#.-]{1,20})/.exec(attributes.get("class") ?? "")?.[1] ?? "";
}

/** Collects output text with paragraph breaks and list prefixes. */
class Writer {
  private chunks: string[] = [];
  private pendingBreak = 0;
  private lineStart = true;
  private prefix = "";
  length = 0;

  /** Ask for a line break (1) or a blank line (2) before the next text. */
  requestBreak(lines: 1 | 2): void {
    if (this.length === 0) return;
    this.pendingBreak = Math.max(this.pendingBreak, lines);
  }

  /** Set the prefix the next line starts with (a list bullet) without a blank line. */
  startLine(prefix: string): void {
    if (this.length > 0) this.pendingBreak = Math.max(this.pendingBreak, 1);
    this.prefix = prefix;
  }

  /** Append collapsed inline text. */
  inline(text: string): void {
    let value = text.replace(/[\s\u00a0]+/g, (spaces) => (spaces.includes("\u00a0") && spaces.trim() === "" ? " " : " "));
    if (this.lineStart || this.pendingBreak > 0) value = value.replace(/^ +/, "");
    if (value === "") return;
    if (!this.lineStart && this.pendingBreak === 0 && value.startsWith(" ") && this.endsWithSpace()) value = value.slice(1);
    if (value === "") return;
    this.write(value);
  }

  /** Append text verbatim (preformatted). */
  raw(text: string): void {
    if (text !== "") this.write(text);
  }

  /** Whether the output so far ends a line. */
  endsWithNewline(): boolean {
    return this.lineStart;
  }

  private endsWithSpace(): boolean {
    const last = this.chunks[this.chunks.length - 1];
    return last !== undefined && /\s$/.test(last);
  }

  private write(value: string): void {
    if (this.pendingBreak > 0 || (this.lineStart && this.prefix !== "")) {
      if (this.length > 0 && this.pendingBreak > 0) this.push("\n".repeat(this.pendingBreak));
      if (this.prefix !== "") this.push(this.prefix);
      this.pendingBreak = 0;
      this.prefix = "";
    }
    this.push(value);
    this.lineStart = value.endsWith("\n");
  }

  private push(value: string): void {
    this.chunks.push(value);
    this.length += value.length;
  }

  text(): string {
    return this.chunks
      .join("")
      .split("\n")
      .map((line) => line.replace(/[ \t]+$/, ""))
      .join("\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }
}

interface Open {
  name: string;
  skip: boolean;
  chrome: boolean;
  main: boolean;
  link?: { href: string; started: boolean };
  code?: { started: boolean };
  list?: { ordered: boolean; index: number };
  /** A table row's cells so far. */
  cells?: number;
  /** A preformatted block's fence, written before its first text. */
  fence?: { started: boolean; language: string };
}

/** Extract a page's title and readable text. `baseUrl` resolves relative links. */
export function htmlToText(html: string, baseUrl?: string): PageText {
  const all = new Writer();
  const main = new Writer();
  const stack: Open[] = [];
  let title: string | undefined;
  let description: string | undefined;
  let base = baseUrl;
  let skipDepth = 0;
  let chromeDepth = 0;
  let mainDepth = 0;
  let preDepth = 0;

  const writers = (): Writer[] => (mainDepth > 0 ? [all, main] : [all]);
  const visible = (): boolean => skipDepth === 0 && (chromeDepth === 0 || mainDepth > 0);
  const lists = (): Open[] => stack.filter((entry) => entry.list !== undefined);

  const emit = (text: string): void => {
    if (!visible()) return;
    if (preDepth === 0 && text.trim() === "") {
      for (const writer of writers()) writer.inline(text);
      return;
    }
    for (const entry of stack) {
      if (entry.fence && !entry.fence.started) {
        entry.fence.started = true;
        for (const writer of writers()) writer.raw(`\`\`\`${entry.fence.language}\n`);
      }
      if (entry.link && !entry.link.started) {
        entry.link.started = true;
        for (const writer of writers()) writer.inline("[");
      }
      if (entry.code && !entry.code.started) {
        entry.code.started = true;
        for (const writer of writers()) writer.inline("`");
      }
    }
    for (const writer of writers()) (preDepth > 0 ? writer.raw(text) : writer.inline(text));
  };
  const blockBreak = (lines: 1 | 2): void => {
    if (!visible()) return;
    for (const writer of writers()) writer.requestBreak(lines);
  };

  const close = (entry: Open): void => {
    if (entry.link?.started) for (const writer of writers()) writer.inline(`](${entry.link.href})`);
    if (entry.code?.started) for (const writer of writers()) writer.inline("`");
    if (entry.fence?.started && visible()) {
      for (const writer of writers()) {
        writer.raw(writer.endsWithNewline() ? "```" : "\n```");
        writer.requestBreak(2);
      }
    }
    const heading = HEADING.exec(entry.name);
    if (heading || PARAGRAPH.has(entry.name)) blockBreak(2);
    else if (BLOCK.has(entry.name) || entry.name === "li" || entry.name === "tr") blockBreak(1);
    if (entry.skip) skipDepth -= 1;
    if (entry.chrome) chromeDepth -= 1;
    if (entry.main) mainDepth -= 1;
    if (entry.name === "pre") preDepth -= 1;
  };
  const closeTo = (index: number): void => {
    while (stack.length > index) close(stack.pop()!);
  };
  const closeNamed = (names: Set<string>, stopAt: Set<string>): void => {
    for (let i = stack.length - 1; i >= 0; i -= 1) {
      const name = stack[i]!.name;
      if (names.has(name)) {
        closeTo(i);
        return;
      }
      if (stopAt.has(name)) return;
    }
  };

  const open = (name: string, attributes: Map<string, string>): void => {
    // Implied ends: a new block closes an open paragraph, a new item its sibling.
    if (BLOCK.has(name) || HEADING.test(name) || name === "pre") closeNamed(new Set(["p"]), new Set(["div", "li", "td", "th", "blockquote"]));
    if (name === "li") closeNamed(new Set(["li"]), new Set(["ul", "ol"]));
    if (name === "tr") closeNamed(new Set(["tr"]), new Set(["table"]));
    if (name === "td" || name === "th") closeNamed(new Set(["td", "th"]), new Set(["tr", "table"]));
    if (name === "dt" || name === "dd") closeNamed(new Set(["dt", "dd"]), new Set(["dl"]));

    const hidden =
      attributes.has("hidden") ||
      attributes.get("aria-hidden") === "true" ||
      /display\s*:\s*none|visibility\s*:\s*hidden/i.test(attributes.get("style") ?? "");
    const role = attributes.get("role");
    const boilerplate = !NEVER_BOILERPLATE.has(name) && BOILERPLATE.test(`${attributes.get("class") ?? ""} ${attributes.get("id") ?? ""}`);
    const entry: Open = {
      name,
      skip: SKIPPED.has(name) || hidden || boilerplate || role === "dialog" || role === "menu",
      chrome: CHROME.has(name) || role === "navigation" || role === "banner" || role === "contentinfo",
      main: name === "main" || name === "article" || role === "main"
    };

    const heading = HEADING.exec(name);
    if (heading) {
      blockBreak(2);
      if (visible() && !entry.skip) for (const writer of writers()) writer.startLine(`${"#".repeat(Number(heading[1]))} `);
    } else if (name === "li") {
      const list = lists().at(-1)?.list;
      const depth = Math.max(0, lists().length - 1);
      const bullet = list?.ordered ? `${(list.index += 1)}. ` : "- ";
      if (visible() && !entry.skip) for (const writer of writers()) writer.startLine(`${"  ".repeat(depth)}${bullet}`);
    } else if (name === "ul" || name === "ol") {
      blockBreak(lists().length > 0 ? 1 : 2);
      entry.list = { ordered: name === "ol", index: Number.parseInt(attributes.get("start") ?? "1", 10) - 1 || 0 };
    } else if (name === "pre") {
      blockBreak(2);
    } else if (name === "td" || name === "th") {
      const row = stack.findLast((item) => item.name === "tr");
      if (row !== undefined) {
        if ((row.cells ?? 0) > 0 && visible()) for (const writer of writers()) writer.inline(" | ");
        row.cells = (row.cells ?? 0) + 1;
      }
    } else if (PARAGRAPH.has(name)) {
      blockBreak(2);
    } else if (BLOCK.has(name) || name === "tr") {
      blockBreak(1);
    } else if (name === "a") {
      const href = linkTarget(attributes.get("href"), base);
      if (href !== undefined) entry.link = { href, started: false };
    } else if (name === "code" && preDepth === 0) {
      entry.code = { started: false };
    } else if (name === "code") {
      const fence = stack.findLast((item) => item.fence !== undefined)?.fence;
      if (fence && !fence.started && fence.language === "") fence.language = languageOf(attributes);
    }

    stack.push(entry);
    if (entry.skip) skipDepth += 1;
    if (entry.chrome) chromeDepth += 1;
    if (entry.main) mainDepth += 1;
    if (name === "pre") {
      preDepth += 1;
      entry.fence = { started: false, language: languageOf(attributes) };
    }
  };

  let index = 0;
  const length = html.length;
  while (index < length) {
    const lt = html.indexOf("<", index);
    if (lt === -1) {
      emit(decodeEntities(html.slice(index)));
      break;
    }
    if (lt > index) emit(decodeEntities(html.slice(index, lt)));
    if (html.startsWith("<!--", lt)) {
      const end = html.indexOf("-->", lt + 4);
      index = end === -1 ? length : end + 3;
      continue;
    }
    if (html.startsWith("<![CDATA[", lt)) {
      const end = html.indexOf("]]>", lt + 9);
      emit(html.slice(lt + 9, end === -1 ? length : end));
      index = end === -1 ? length : end + 3;
      continue;
    }
    if (html[lt + 1] === "!" || html[lt + 1] === "?") {
      const end = html.indexOf(">", lt + 2);
      index = end === -1 ? length : end + 1;
      continue;
    }
    const tag = /^<(\/?)([a-zA-Z][a-zA-Z0-9:-]*)((?:[^>"']|"[^"]*"|'[^']*')*)>/.exec(html.slice(lt, lt + 4096));
    if (tag === null) {
      emit("<");
      index = lt + 1;
      continue;
    }
    index = lt + tag[0].length;
    const closing = tag[1] === "/";
    const name = tag[2]!.toLowerCase();
    const attributeSource = tag[3] ?? "";

    if (closing) {
      const at = stack.findLastIndex((entry) => entry.name === name);
      if (at !== -1) closeTo(at);
      continue;
    }
    const attributes = parseAttributes(attributeSource);
    if (name === "meta" && description === undefined && /^(?:description|og:description)$/i.test(attributes.get("name") ?? attributes.get("property") ?? "")) {
      description = attributes.get("content")?.replace(/\s+/g, " ").trim() || undefined;
      continue;
    }
    if (name === "base" && base !== undefined) {
      base = linkTarget(attributes.get("href"), base) ?? base;
      continue;
    }
    if (name === "br") {
      if (visible()) for (const writer of writers()) (preDepth > 0 ? writer.raw("\n") : writer.requestBreak(1));
      continue;
    }
    if (name === "hr") {
      blockBreak(2);
      continue;
    }
    if (RAW_TEXT.has(name)) {
      const end = html.slice(index).search(new RegExp(`</${name}\\s*>`, "i"));
      const content = html.slice(index, end === -1 ? length : index + end);
      index = end === -1 ? length : index + end + html.slice(index + end).indexOf(">") + 1;
      if (name === "title" && title === undefined) title = decodeEntities(content).replace(/\s+/g, " ").trim() || undefined;
      else if (name === "textarea" && visible()) emit(decodeEntities(content));
      continue;
    }
    if (VOID.has(name) || attributeSource.trimEnd().endsWith("/")) {
      if (name === "img" && visible()) {
        const alt = attributes.get("alt")?.trim();
        const inLink = stack.some((entry) => entry.link !== undefined);
        if (alt && inLink) emit(alt);
      }
      continue;
    }
    open(name, attributes);
  }
  closeTo(0);

  const mainText = main.text();
  const text = mainText.length >= MAIN_MIN_CHARS ? mainText : all.text();
  return { ...(title === undefined ? {} : { title }), ...(description === undefined ? {} : { description }), text };
}
