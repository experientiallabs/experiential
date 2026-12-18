/**
 * Readers for the config formats other AI apps keep their MCP servers in: JSON with comments and
 * trailing commas, one top-level member of a very large JSON file, and the subset of TOML a
 * `[mcp_servers.<name>]` table uses. Pure functions; nothing here touches the disk.
 */

/** The end of the JSON string that starts at `start` (a quote), or -1. */
function stringEnd(text: string, start: number): number {
  for (let at = start + 1; at < text.length; at++) {
    if (text[at] === "\\") { at++; continue; }
    if (text[at] === '"') return at + 1;
  }
  return -1;
}

/** Removes // and /* comments and commas before a closing bracket, leaving strings intact. */
export function relaxedJson(text: string): string {
  let out = "";
  for (let at = 0; at < text.length;) {
    const char = text[at]!;
    if (char === '"') {
      const end = stringEnd(text, at);
      if (end < 0) return out + text.slice(at);
      out += text.slice(at, end);
      at = end;
    } else if (char === "/" && text[at + 1] === "/") {
      while (at < text.length && text[at] !== "\n") at++;
    } else if (char === "/" && text[at + 1] === "*") {
      const end = text.indexOf("*/", at + 2);
      at = end < 0 ? text.length : end + 2;
    } else if (char === ",") {
      let next = at + 1;
      while (next < text.length && /\s/.test(text[next]!)) next++;
      if (text[next] !== "}" && text[next] !== "]") out += char;
      at++;
    } else { out += char; at++; }
  }
  return out;
}

/** The end of the JSON value at `start`, skipping nested objects, arrays and strings; -1 when malformed. */
function valueEnd(text: string, start: number): number {
  if (text[start] === '"') return stringEnd(text, start);
  if (text[start] !== "{" && text[start] !== "[") {
    let at = start;
    while (at < text.length && !/[\s,}\]]/.test(text[at]!)) at++;
    return at > start ? at : -1;
  }
  let depth = 0;
  for (let at = start; at < text.length; at++) {
    const char = text[at]!;
    if (char === '"') { const end = stringEnd(text, at); if (end < 0) return -1; at = end - 1; continue; }
    if (char === "{" || char === "[") depth++;
    else if ((char === "}" || char === "]") && --depth === 0) return at + 1;
  }
  return -1;
}

/**
 * Parses only one top-level member of a JSON object, so a large file (one that also keeps every
 * project's history) is not parsed whole. Undefined when the member is absent or anything is malformed.
 */
export function jsonMember(text: string, name: string): unknown {
  const skip = (at: number) => { while (at < text.length && /\s/.test(text[at]!)) at++; return at; };
  let at = skip(text.charCodeAt(0) === 0xfeff ? 1 : 0);
  if (text[at] !== "{") return undefined;
  at = skip(at + 1);
  let found: string | undefined;
  while (text[at] === '"') {
    const keyEnd = stringEnd(text, at);
    if (keyEnd < 0) return undefined;
    let key: unknown;
    try { key = JSON.parse(text.slice(at, keyEnd)); } catch { return undefined; }
    at = skip(keyEnd);
    if (text[at] !== ":") return undefined;
    at = skip(at + 1);
    const end = valueEnd(text, at);
    if (end < 0) return undefined;
    if (key === name) found = text.slice(at, end);
    at = skip(end);
    if (text[at] === ",") { at = skip(at + 1); continue; }
    break;
  }
  if (text[at] !== "}" || found === undefined) return undefined;
  try { return JSON.parse(found); } catch { return undefined; }
}

type TomlValue = string | number | boolean | TomlValue[] | { [key: string]: TomlValue };
export type TomlTable = { [key: string]: TomlValue };

class TomlReader {
  at = 0;
  constructor(readonly text: string) {}
  fail(): never { throw new Error("This TOML file cannot be read."); }
  spaces() { while (this.at < this.text.length && /[ \t]/.test(this.text[this.at]!)) this.at++; }
  blank() {
    for (;;) {
      while (this.at < this.text.length && /\s/.test(this.text[this.at]!)) this.at++;
      if (this.text[this.at] !== "#") return;
      while (this.at < this.text.length && this.text[this.at] !== "\n") this.at++;
    }
  }
  key(): string {
    this.spaces();
    const char = this.text[this.at];
    if (char === '"' || char === "'") return this.string();
    const match = /^[A-Za-z0-9_-]+/.exec(this.text.slice(this.at));
    if (!match) this.fail();
    this.at += match[0].length;
    return match[0];
  }
  dotted(): string[] {
    const keys = [this.key()];
    for (;;) { this.spaces(); if (this.text[this.at] !== ".") return keys; this.at++; keys.push(this.key()); }
  }
  string(): string {
    const quote = this.text[this.at]!;
    if (this.text.startsWith(quote.repeat(3), this.at)) {
      const end = this.text.indexOf(quote.repeat(3), this.at + 3);
      if (end < 0) this.fail();
      const raw = this.text.slice(this.at + 3, end).replace(/^\n/, "");
      this.at = end + 3;
      return quote === '"' ? this.unescape(raw) : raw;
    }
    let out = "";
    for (this.at++; this.at < this.text.length; this.at++) {
      const char = this.text[this.at]!;
      if (char === "\n") this.fail();
      if (char === quote) { this.at++; return quote === '"' ? this.unescape(out) : out; }
      if (char === "\\" && quote === '"') { out += char + this.text[++this.at]; continue; }
      out += char;
    }
    this.fail();
  }
  unescape(raw: string): string {
    return raw.replace(/\\(u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|.)/g, (_, code: string) => {
      if (code[0] === "u" || code[0] === "U") return String.fromCodePoint(Number.parseInt(code.slice(1), 16));
      return ({ n: "\n", t: "\t", r: "\r", b: "\b", f: "\f", '"': '"', "\\": "\\" } as Record<string, string>)[code] ?? code;
    });
  }
  value(): TomlValue {
    this.spaces();
    const char = this.text[this.at];
    if (char === '"' || char === "'") return this.string();
    if (char === "[") {
      const list: TomlValue[] = [];
      this.at++;
      for (;;) {
        this.blank();
        if (this.text[this.at] === "]") { this.at++; return list; }
        list.push(this.value());
        this.blank();
        if (this.text[this.at] === ",") this.at++;
        else if (this.text[this.at] !== "]") this.fail();
      }
    }
    if (char === "{") {
      const table: TomlTable = {};
      this.at++;
      for (;;) {
        this.spaces();
        if (this.text[this.at] === "}") { this.at++; return table; }
        const keys = this.dotted();
        this.spaces();
        if (this.text[this.at] !== "=") this.fail();
        this.at++;
        assign(table, keys, this.value(), this);
        this.spaces();
        if (this.text[this.at] === ",") this.at++;
        else if (this.text[this.at] !== "}") this.fail();
      }
    }
    const match = /^(true|false|[+-]?[0-9][0-9_]*(?:\.[0-9_]+)?(?:[eE][+-]?[0-9]+)?)/.exec(this.text.slice(this.at));
    if (!match) this.fail();
    this.at += match[0].length;
    return match[0] === "true" ? true : match[0] === "false" ? false : Number(match[0].replace(/_/g, ""));
  }
}

function assign(table: TomlTable, keys: string[], value: TomlValue, reader: TomlReader): void {
  let at = table;
  for (const key of keys.slice(0, -1)) {
    const next = at[key] ??= {};
    if (typeof next !== "object" || Array.isArray(next)) reader.fail();
    at = next as TomlTable;
  }
  const last = keys.at(-1)!;
  if (last in at) reader.fail();
  at[last] = value;
}

/**
 * The TOML that config files with `[section.sub]` tables, `key = value` pairs, strings, numbers,
 * booleans, arrays and inline tables use. Arrays of tables (`[[x]]`) are read and kept as lists.
 */
export function parseToml(text: string): TomlTable {
  const reader = new TomlReader(text.replace(/\r\n?/g, "\n"));
  const root: TomlTable = {};
  let current = root;
  for (;;) {
    reader.blank();
    if (reader.at >= reader.text.length) return root;
    if (reader.text[reader.at] === "[") {
      const list = reader.text[reader.at + 1] === "[";
      reader.at += list ? 2 : 1;
      const keys = reader.dotted();
      reader.spaces();
      if (!reader.text.startsWith(list ? "]]" : "]", reader.at)) reader.fail();
      reader.at += list ? 2 : 1;
      let at = root;
      for (const [index, key] of keys.entries()) {
        const last = index === keys.length - 1;
        if (last && list) {
          const items = (at[key] ??= []) as TomlValue[];
          if (!Array.isArray(items)) reader.fail();
          const item: TomlTable = {};
          items.push(item);
          at = item;
        } else {
          let next = at[key] ??= {};
          if (Array.isArray(next)) next = next.at(-1) ?? reader.fail();
          if (typeof next !== "object") reader.fail();
          at = next as TomlTable;
        }
      }
      current = at;
      continue;
    }
    const keys = reader.dotted();
    reader.spaces();
    if (reader.text[reader.at] !== "=") reader.fail();
    reader.at++;
    assign(current, keys, reader.value(), reader);
    reader.spaces();
    if (reader.text[reader.at] === "#") continue;
    if (reader.at < reader.text.length && reader.text[reader.at] !== "\n") reader.fail();
  }
}
