import { deflateSync } from "node:zlib";
import { expect, it } from "vitest";
import { docxBlocks, parseDelimited, tableCsv, pdfText, readZip, sniffDelimiter, xlsxSheet, xmlText, TABLE_ROWS } from "./files-docs.js";
import { makeDocx, makePdf, makeXlsx, makeZip } from "./files.fixture.js";

it("parses CSV with quotes, doubled quotes, newlines in cells and CRLF", () => {
  const table = parseDelimited('name,note\r\n"Ada, L.","said ""hi""\nthen left"\r\nBo,\n', ",");
  expect(table.rows).toEqual([["name", "note"], ["Ada, L.", 'said "hi"\nthen left'], ["Bo", ""]]);
  expect(table).toMatchObject({ totalRows: 3, columns: 2, truncated: false });
  expect(parseDelimited("a\tb\n1\t2", "\t").rows).toEqual([["a", "b"], ["1", "2"]]);
  expect(sniffDelimiter("a;b;c\n1;2;3")).toBe(";");
  expect(() => parseDelimited('a,"open\n', ",")).toThrow(/quote that never closes/);
});

it("keeps at most the row limit and counts the rest", () => {
  const table = parseDelimited(Array.from({ length: TABLE_ROWS + 5 }, (_value, index) => `${index}`).join("\n"), ",");
  expect(table.rows).toHaveLength(TABLE_ROWS);
  expect(table).toMatchObject({ totalRows: TABLE_ROWS + 5, truncated: true });
});

it("reads zip entries and refuses non-archives", () => {
  const zip = readZip(makeZip({ "a.txt": "alpha", "dir/b.txt": "beta" }));
  expect(zip.names).toEqual(["a.txt", "dir/b.txt"]);
  expect(zip.read("dir/b.txt")?.toString()).toBe("beta");
  expect(zip.read("missing")).toBeNull();
  expect(() => readZip(Buffer.from("not a zip at all, sorry about that"))).toThrow(/not a readable document/);
});

it("reads a Word document's headings and paragraphs, and decodes entities", () => {
  expect(docxBlocks(makeDocx("Plan", ["First <step> & more", "Second"]))).toEqual([
    { text: "Plan", heading: 1 }, { text: "First <step> & more" }, { text: "Second" },
  ]);
  expect(xmlText("&#65;&#x42;&quot;")).toBe('AB"');
});

it("reads a workbook's first sheet with shared strings and numbers", () => {
  const sheet = xlsxSheet(makeXlsx("Budget", [["Item", "Cost"], ["Laptop", 1200], ["Desk", 300]]));
  expect(sheet.sheets).toEqual(["Budget", "Notes"]);
  expect(sheet.sheet).toBe("Budget");
  expect(sheet.table.rows).toEqual([["Item", "Cost"], ["Laptop", "1200"], ["Desk", "300"]]);
  expect(xlsxSheet(makeXlsx("Budget", [["a"]]), 1)).toMatchObject({ sheet: "Notes", index: 1, table: { rows: [] } });
});

it("counts a PDF's pages and reads its text from compressed content streams", () => {
  const pdf = pdfText(makePdf([["Quarterly report", "Revenue grew (a lot)"], ["Page two text"]]));
  expect(pdf.pages).toBe(2);
  expect(pdf.text).toContain("Quarterly report\nRevenue grew (a lot)");
  expect(pdf.text).toContain("Page two text");
  // Each page's text, in page order, for Page N of M.
  expect(pdf.pageTexts).toEqual(["Quarterly report\nRevenue grew (a lot)", "Page two text"]);
  expect(() => pdfText(Buffer.from("hello"))).toThrow(/not a PDF/);
});

it("maps hex strings through a ToUnicode CMap", () => {
  const cmap = deflateSync(Buffer.from("beginbfchar\n<0001> <0048>\n<0002> <0069>\nendbfchar"));
  const content = deflateSync(Buffer.from("BT <00010002> Tj ET"));
  const stream = (data: Buffer) => Buffer.concat([Buffer.from(`<< /Filter /FlateDecode /Length ${data.length} >>\nstream\n`), data, Buffer.from("\nendstream\n")]);
  const pdf = Buffer.concat([Buffer.from("%PDF-1.5\n1 0 obj\n<< /Type /Page >>\nendobj\n2 0 obj\n"), stream(cmap), Buffer.from("endobj\n3 0 obj\n"), stream(content), Buffer.from("endobj\n")]);
  expect(pdfText(pdf)).toEqual({ pages: 1, text: "Hi" });
});

it("writes rows as CSV, quoting what needs it", () => {
  expect(tableCsv([["a", "b,c"], ["say \"hi\"", "line\nbreak"]])).toBe('a,"b,c"\r\n"say ""hi""","line\nbreak"\r\n');
  expect(tableCsv([])).toBe("");
});
