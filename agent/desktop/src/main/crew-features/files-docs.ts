import { inflateRawSync, inflateSync } from "node:zlib";
import type { FilesDocBlock, FilesTable } from "./files-types.js";

/**
 * Small, pure readers for the preview pane: CSV/TSV, a zip reader (for .docx and .xlsx) and PDF
 * text. Each is bounded: entries, expanded bytes, rows, columns and characters.
 */

export const TABLE_ROWS = 2000;
export const TABLE_COLUMNS = 200;
const ZIP_ENTRIES = 20_000;
const ZIP_ENTRY_BYTES = 48 * 1024 * 1024;
const TEXT_CHARS = 400_000;

/** Parses CSV (or TSV with a tab) into rows, keeping at most `TABLE_ROWS` and `TABLE_COLUMNS`. */
export function parseDelimited(text: string, delimiter: "," | "\t" | ";"): FilesTable {
  const rows: string[][] = [];
  let row: string[] = [], field = "", quoted = false, totalRows = 0, columns = 0, truncated = false;
  const endRow = () => {
    row.push(field); field = "";
    if (!(row.length === 1 && row[0] === "" )) {
      totalRows += 1;
      columns = Math.max(columns, row.length);
      if (rows.length < TABLE_ROWS) rows.push(row.length > TABLE_COLUMNS ? (truncated = true, row.slice(0, TABLE_COLUMNS)) : row);
      else truncated = true;
    }
    row = [];
  };
  const body = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  for (let index = 0; index < body.length; index += 1) {
    const char = body[index]!;
    if (quoted) {
      if (char === '"') {
        if (body[index + 1] === '"') { field += '"'; index += 1; } else quoted = false;
      } else field += char;
    } else if (char === '"' && field === "") quoted = true;
    else if (char === delimiter) { row.push(field); field = ""; }
    else if (char === "\n") endRow();
    else if (char === "\r") { if (body[index + 1] !== "\n") endRow(); }
    else field += char;
  }
  if (quoted) throw new Error("This table has a quote that never closes.");
  if (field !== "" || row.length) endRow();
  return { rows, totalRows, columns: Math.min(columns, TABLE_COLUMNS), truncated: truncated || columns > TABLE_COLUMNS };
}

/** Guesses a CSV's delimiter from its first line. */
export function sniffDelimiter(text: string): "," | ";" {
  const first = text.slice(0, text.indexOf("\n") === -1 ? undefined : text.indexOf("\n"));
  return (first.match(/;/g)?.length ?? 0) > (first.match(/,/g)?.length ?? 0) ? ";" : ",";
}

/** The entries of a zip archive, read lazily. Refuses Zip64, encryption and archives past the limits. */
export function readZip(buffer: Buffer): { names: string[]; read(name: string): Buffer | null } {
  let end = -1;
  for (let index = buffer.length - 22; index >= Math.max(0, buffer.length - 22 - 65_535); index -= 1) {
    if (buffer.readUInt32LE(index) === 0x06054b50) { end = index; break; }
  }
  if (end < 0) throw new Error("This file is not a readable document.");
  const count = buffer.readUInt16LE(end + 10);
  let offset = buffer.readUInt32LE(end + 16);
  if (count === 0xffff || offset === 0xffffffff) throw new Error("This document is too large to preview here.");
  if (count > ZIP_ENTRIES) throw new Error("This document has too many parts to preview here.");
  const entries = new Map<string, { method: number; size: number; compressed: number; local: number; flags: number }>();
  for (let index = 0; index < count; index += 1) {
    if (offset + 46 > buffer.length || buffer.readUInt32LE(offset) !== 0x02014b50) throw new Error("This document is damaged.");
    const nameLength = buffer.readUInt16LE(offset + 28);
    const name = buffer.subarray(offset + 46, offset + 46 + nameLength).toString("utf8");
    entries.set(name, {
      flags: buffer.readUInt16LE(offset + 8), method: buffer.readUInt16LE(offset + 10), compressed: buffer.readUInt32LE(offset + 20),
      size: buffer.readUInt32LE(offset + 24), local: buffer.readUInt32LE(offset + 42),
    });
    offset += 46 + nameLength + buffer.readUInt16LE(offset + 30) + buffer.readUInt16LE(offset + 32);
  }
  return {
    names: [...entries.keys()],
    read(name) {
      const entry = entries.get(name);
      if (!entry) return null;
      if (entry.flags & 1) throw new Error("This document is encrypted.");
      if (entry.size > ZIP_ENTRY_BYTES) throw new Error("This document is too large to preview here.");
      const local = entry.local;
      if (local + 30 > buffer.length || buffer.readUInt32LE(local) !== 0x04034b50) throw new Error("This document is damaged.");
      const start = local + 30 + buffer.readUInt16LE(local + 26) + buffer.readUInt16LE(local + 28);
      const data = buffer.subarray(start, start + entry.compressed);
      if (entry.method === 0) return Buffer.from(data);
      if (entry.method === 8) return inflateRawSync(data, { maxOutputLength: ZIP_ENTRY_BYTES });
      throw new Error("This document uses a compression this preview cannot read.");
    },
  };
}

/** Decodes the five XML entities and numeric references. */
export function xmlText(value: string): string {
  return value.replace(/&(lt|gt|amp|quot|apos|#\d+|#x[0-9a-f]+);/gi, (_match, entity: string) => {
    switch (entity.toLowerCase()) {
      case "lt": return "<";
      case "gt": return ">";
      case "amp": return "&";
      case "quot": return '"';
      case "apos": return "'";
      default: {
        const code = entity[1] === "x" || entity[1] === "X" ? Number.parseInt(entity.slice(2), 16) : Number.parseInt(entity.slice(1), 10);
        return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : "";
      }
    }
  });
}

function attributes(tag: string): Record<string, string> {
  const result: Record<string, string> = {};
  for (const match of tag.matchAll(/([\w:]+)="([^"]*)"/g)) result[match[1]!] = xmlText(match[2]!);
  return result;
}

/** A .docx document's paragraphs, with heading levels. */
export function docxBlocks(buffer: Buffer): FilesDocBlock[] {
  const xml = readZip(buffer).read("word/document.xml")?.toString("utf8");
  if (!xml) throw new Error("This file is not a Word document.");
  const blocks: FilesDocBlock[] = [];
  let chars = 0;
  for (const paragraph of xml.matchAll(/<w:p[ >][\s\S]*?<\/w:p>/g)) {
    let text = "";
    for (const token of paragraph[0].matchAll(/<w:t(?:\s[^>]*)?>([^<]*)<\/w:t>|<w:tab\/>|<w:br\/>/g)) {
      text += token[1] !== undefined ? xmlText(token[1]) : token[0] === "<w:tab/>" ? "\t" : "\n";
    }
    const style = /<w:pStyle w:val="(Title|Heading(\d))"/.exec(paragraph[0]);
    const heading = style ? (style[2] ? Math.min(Number(style[2]), 4) : 1) : undefined;
    if (!text.trim() && !blocks.length) continue;
    blocks.push(heading ? { text, heading } : { text });
    chars += text.length;
    if (chars > TEXT_CHARS) { blocks.push({ text: "[The rest of this document is not shown.]" }); break; }
  }
  return blocks;
}

function columnIndex(reference: string): number {
  let index = 0;
  for (const char of /^[A-Z]+/.exec(reference)?.[0] ?? "A") index = index * 26 + char.charCodeAt(0) - 64;
  return index - 1;
}

/** A .xlsx workbook's sheet names and one sheet (the first by default) as a table. */
export function xlsxSheet(buffer: Buffer, index = 0): { sheets: string[]; sheet: string; index: number; table: FilesTable } {
  const zip = readZip(buffer);
  const workbook = zip.read("xl/workbook.xml")?.toString("utf8");
  if (!workbook) throw new Error("This file is not a spreadsheet.");
  const sheets = [...workbook.matchAll(/<sheet\s[^>]*\/?>/g)].map((match) => attributes(match[0]));
  if (!sheets.length) throw new Error("This workbook has no sheets.");
  const relations = new Map([...(zip.read("xl/_rels/workbook.xml.rels")?.toString("utf8") ?? "").matchAll(/<Relationship\s[^>]*\/?>/g)]
    .map((match) => attributes(match[0])).map((relation) => [relation.Id ?? "", relation.Target ?? ""]));
  const chosen = Number.isInteger(index) && index >= 0 && index < sheets.length ? index : 0;
  const first = sheets[chosen]!;
  const target = relations.get(first["r:id"] ?? "") ?? "worksheets/sheet1.xml";
  const path = target.startsWith("/") ? target.slice(1) : `xl/${target.replace(/^\.\//, "")}`;
  const xml = zip.read(path)?.toString("utf8");
  if (!xml) throw new Error("This sheet is missing from the workbook.");
  const shared = [...(zip.read("xl/sharedStrings.xml")?.toString("utf8") ?? "").matchAll(/<si>([\s\S]*?)<\/si>/g)]
    .map((item) => [...item[1]!.matchAll(/<t(?:\s[^>]*)?>([^<]*)<\/t>/g)].map((text) => xmlText(text[1]!)).join(""));
  const rows: string[][] = [];
  let totalRows = 0, columns = 0, truncated = false;
  for (const row of xml.matchAll(/<row(?:\s[^>]*)?>([\s\S]*?)<\/row>|<row(?:\s[^>]*)?\/>/g)) {
    totalRows += 1;
    if (rows.length >= TABLE_ROWS) { truncated = true; continue; }
    const cells: string[] = [];
    for (const cell of (row[1] ?? "").matchAll(/<c(\s[^>]*?)?(?:\/>|>([\s\S]*?)<\/c>)/g)) {
      const attrs = attributes(cell[1] ?? "");
      const column = attrs.r ? columnIndex(attrs.r) : cells.length;
      if (column >= TABLE_COLUMNS) { truncated = true; continue; }
      const raw = /<v>([^<]*)<\/v>/.exec(cell[2] ?? "")?.[1];
      const inline = [...(cell[2] ?? "").matchAll(/<t(?:\s[^>]*)?>([^<]*)<\/t>/g)].map((text) => xmlText(text[1]!)).join("");
      const value = attrs.t === "s" ? shared[Number(raw)] ?? "" : attrs.t === "inlineStr" ? inline : attrs.t === "b" ? (raw === "1" ? "TRUE" : "FALSE") : xmlText(raw ?? "");
      while (cells.length < column) cells.push("");
      cells[column] = value;
    }
    columns = Math.max(columns, cells.length);
    rows.push(cells);
  }
  while (rows.length && rows.at(-1)!.every((cell) => cell === "")) rows.pop();
  return { sheets: sheets.map((sheet) => sheet.name ?? "Sheet"), sheet: first.name ?? "Sheet", index: chosen, table: { rows, totalRows: Math.max(totalRows, rows.length), columns, truncated } };
}

/** A PDF's page count and its text, read from its content streams. Fonts with custom encodings may read as gaps. */
export function pdfText(buffer: Buffer): { pages: number; text: string; pageTexts?: string[] } {
  const raw = buffer.toString("latin1");
  if (!raw.startsWith("%PDF-")) throw new Error("This file is not a PDF.");
  const decoded: { dict: string; data: string; object: number | null }[] = [];
  let at = 0;
  while ((at = raw.indexOf("stream", at)) !== -1) {
    if (raw.slice(at - 3, at) === "end") { at += 6; continue; }
    const objectStart = raw.lastIndexOf(" obj", at);
    const dict = raw.slice(objectStart === -1 ? Math.max(0, at - 2048) : objectStart, at);
    let start = at + 6;
    if (raw[start] === "\r") start += 1;
    if (raw[start] === "\n") start += 1;
    const end = raw.indexOf("endstream", start);
    if (end === -1) break;
    at = end + 9;
    let bytes = buffer.subarray(start, end);
    if (/\/Filter\s*\[?\s*\/(DCTDecode|JPXDecode|CCITTFaxDecode|JBIG2Decode|LZWDecode|ASCII85Decode)/.test(dict)) continue;
    if (/\/FlateDecode/.test(dict)) {
      try { bytes = inflateSync(bytes, { maxOutputLength: ZIP_ENTRY_BYTES }); }
      catch {
        try { bytes = inflateSync(bytes.subarray(0, bytes.length - 1), { maxOutputLength: ZIP_ENTRY_BYTES }); } catch { continue; }
      }
    }
    const number = objectStart === -1 ? null : /(\d+)\s+\d+$/.exec(raw.slice(Math.max(0, objectStart - 24), objectStart))?.[1];
    decoded.push({ dict, data: bytes.toString("latin1"), object: number ? Number(number) : null });
  }
  const objects = [raw, ...decoded.filter((stream) => /\/Type\s*\/ObjStm/.test(stream.dict)).map((stream) => stream.data)].join("\n");
  const pages = objects.match(/\/Type\s*\/Page(?![A-Za-z])/g)?.length ?? 0;
  const map = toUnicode(decoded.map((stream) => stream.data).filter((data) => data.includes("beginbf")));
  let text = "";
  for (const stream of decoded) {
    if (!/\bBT\b/.test(stream.data) || !/\bET\b/.test(stream.data)) continue;
    text += contentText(stream.data, map);
    if (text.length > TEXT_CHARS) { text = `${text.slice(0, TEXT_CHARS)}\n[The rest of this document is not shown.]`; break; }
  }
  const tidy = (value: string) => value.replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  const pageTexts = pagesOf(raw, decoded, map)?.map(tidy);
  return { pages, text: tidy(text), ...(pageTexts && pageTexts.length === pages && pageTexts.some(Boolean) ? { pageTexts } : {}) };
}

/**
 * Each page's text, in page order: the page tree's /Kids walked from the root /Pages, each page's
 * /Contents streams read in order. Null when the tree can't be followed (objects in streams, say).
 */
function pagesOf(raw: string, decoded: { data: string; object: number | null }[], map: Map<string, string>): string[] | null {
  const objects = new Map<number, string>();
  for (const match of raw.matchAll(/(?:^|[\r\n])(\d+)\s+0\s+obj\b([\s\S]*?)(?:\bstream\b|\bendobj\b)/g)) objects.set(Number(match[1]), match[2]!);
  const streams = new Map(decoded.filter((stream) => stream.object !== null).map((stream) => [stream.object!, stream.data]));
  const refs = (value: string | undefined) => [...(value ?? "").matchAll(/(\d+)\s+0\s+R/g)].map((match) => Number(match[1]));
  const root = [...objects].find(([, body]) => /\/Type\s*\/Pages\b/.test(body) && !/\/Parent\s/.test(body));
  if (!root) return null;
  const out: string[] = [];
  const seen = new Set<number>();
  const visit = (number: number): boolean => {
    if (seen.has(number) || seen.size > 10_000) return false;
    seen.add(number);
    const body = objects.get(number);
    if (!body) return false;
    if (/\/Type\s*\/Pages\b/.test(body)) return refs(/\/Kids\s*\[([^\]]*)\]/.exec(body)?.[1]).every(visit);
    const contents = /\/Contents\s*(\[[^\]]*\]|\d+\s+0\s+R)/.exec(body)?.[1];
    out.push(refs(contents).map((ref) => streams.get(ref)).filter((data): data is string => data !== undefined).map((data) => contentText(data, map)).join(""));
    return true;
  };
  return visit(root[0]) ? out : null;
}

/** One map from every ToUnicode CMap in the file: a heuristic that reads most single-font documents. */
function toUnicode(cmaps: string[]): Map<string, string> {
  const map = new Map<string, string>();
  const unicode = (hex: string) => {
    let out = "";
    for (let index = 0; index + 4 <= hex.length; index += 4) out += String.fromCharCode(Number.parseInt(hex.slice(index, index + 4), 16));
    return out;
  };
  for (const cmap of cmaps) {
    for (const block of cmap.matchAll(/beginbfchar([\s\S]*?)endbfchar/g)) {
      for (const pair of block[1]!.matchAll(/<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>/g)) map.set(pair[1]!.toLowerCase(), unicode(pair[2]!));
    }
    for (const block of cmap.matchAll(/beginbfrange([\s\S]*?)endbfrange/g)) {
      for (const range of block[1]!.matchAll(/<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>/g)) {
        const low = Number.parseInt(range[1]!, 16), high = Number.parseInt(range[2]!, 16), base = Number.parseInt(range[3]!, 16);
        if (high - low > 4096) continue;
        for (let code = low; code <= high; code += 1) map.set(code.toString(16).padStart(range[1]!.length, "0"), String.fromCharCode(base + code - low));
      }
    }
  }
  return map;
}

function hexString(hex: string, map: Map<string, string>): string {
  const clean = hex.replace(/\s+/g, "").toLowerCase();
  if (map.size) {
    const width = [...map.keys()][0]!.length;
    let out = "";
    for (let index = 0; index + width <= clean.length; index += width) out += map.get(clean.slice(index, index + width)) ?? "";
    if (out) return out;
  }
  const bytes = Buffer.from(clean.length % 2 ? `${clean}0` : clean, "hex");
  if (bytes[0] === 0xfe && bytes[1] === 0xff) return bytes.subarray(2).swap16().toString("utf16le");
  return [...bytes].every((byte) => byte >= 0x20 || byte === 0x0a || byte === 0x09) ? bytes.toString("latin1") : "";
}

function literalString(source: string, start: number): { value: string; end: number } {
  let depth = 1, value = "", index = start + 1;
  for (; index < source.length && depth > 0; index += 1) {
    const char = source[index]!;
    if (char === "\\") {
      const next = source[index + 1] ?? "";
      index += 1;
      if (/[0-7]/.test(next)) {
        const octal = /^[0-7]{1,3}/.exec(source.slice(index, index + 3))![0];
        value += String.fromCharCode(Number.parseInt(octal, 8));
        index += octal.length - 1;
      } else if (next === "\r" || next === "\n") { if (next === "\r" && source[index + 1] === "\n") index += 1; }
      else value += ({ n: "\n", r: "\r", t: "\t", b: "\b", f: "\f" } as Record<string, string>)[next] ?? next;
    } else if (char === "(") { depth += 1; value += char; }
    else if (char === ")") { depth -= 1; if (depth) value += char; }
    else value += char;
  }
  return { value, end: index };
}

/** The text a content stream draws, in drawing order, with line breaks at text moves. */
function contentText(source: string, map: Map<string, string>): string {
  let out = "", operands: (string | number | (string | number)[])[] = [], array: (string | number)[] | null = null;
  const push = (value: string | number) => { if (array) array.push(value); else operands.push(value); };
  for (let index = 0; index < source.length;) {
    const char = source[index]!;
    if (char === "(") { const read = literalString(source, index); push(read.value); index = read.end; continue; }
    if (char === "<" && source[index + 1] !== "<") {
      const end = source.indexOf(">", index);
      if (end === -1) break;
      push(hexString(source.slice(index + 1, end), map)); index = end + 1; continue;
    }
    if (char === "[") { array = []; index += 1; continue; }
    if (char === "]") { if (array) operands.push(array); array = null; index += 1; continue; }
    if (char === "%") { const end = source.indexOf("\n", index); index = end === -1 ? source.length : end; continue; }
    const token = /^[^\s()<>[\]{}/%]+|^\/[^\s()<>[\]{}/%]*/.exec(source.slice(index, index + 64))?.[0];
    if (!token) { index += 1; continue; }
    index += token.length;
    if (token.startsWith("/")) { operands.push(token); continue; }
    const number = Number(token);
    if (!Number.isNaN(number)) { push(number); continue; }
    switch (token) {
      case "Tj": case "'": case '"': {
        if (token !== "Tj") out += "\n";
        const value = operands.at(-1);
        if (typeof value === "string") out += value;
        break;
      }
      case "TJ": {
        const value = operands.at(-1);
        if (Array.isArray(value)) for (const part of value) out += typeof part === "string" ? part : part < -200 ? " " : "";
        break;
      }
      case "Td": case "TD": { const y = operands.at(-1); if (typeof y === "number" && y !== 0) out += "\n"; else out += " "; break; }
      case "T*": out += "\n"; break;
      case "Tm": out += "\n"; break;
      case "ET": out += "\n"; break;
      default: break;
    }
    operands = [];
  }
  return out.replace(/\n(?=\n)/g, "\n");
}

/** Rows as CSV text: cells with a comma, quote or line break are quoted. */
export function tableCsv(rows: string[][]): string {
  const cell = (value: string) => /[",\r\n]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
  return rows.map((row) => row.map(cell).join(",")).join("\r\n") + (rows.length ? "\r\n" : "");
}
