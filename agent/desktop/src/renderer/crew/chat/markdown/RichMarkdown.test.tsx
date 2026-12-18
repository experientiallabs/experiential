import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { codeCaption, codeFileName } from "./CodeCard.js";
import { Expandable, foldText, isLong } from "./Expandable.js";
import { RichMarkdown } from "./RichMarkdown.js";
import { isLargeTable, tableCsv, viewRows, type TableData } from "./RichTable.js";

const invoke = vi.fn(async () => undefined);
beforeEach(() => { vi.stubGlobal("window", { desktop: { crew: { invoke }, copyText: vi.fn(async () => {}) } }); });
afterEach(() => { vi.unstubAllGlobals(); invoke.mockClear(); });

const html = (content: string, extra: Partial<Parameters<typeof RichMarkdown>[0]> = {}) =>
  renderToStaticMarkup(<RichMarkdown content={content} conversationId="c" {...extra} />);

it("renders a small table inline and a repaired one with its rows", () => {
  const out = html("| Name | Score |\n| Ada | 3 |");
  expect(out).toContain("md-table-inline");
  expect(out).toContain("<td");
  expect(out).toContain("Ada");
  expect(out).not.toContain("Search all rows");
});

it("gives a large table search, CSV, expand and a row count", () => {
  const rows = Array.from({ length: 12 }, (_, index) => `| r${index} | ${index} |`).join("\n");
  const out = html(`| Key | Value |\n|---|---|\n${rows}`);
  expect(out).toContain('placeholder="Search all rows"');
  expect(out).toContain("Copy results as CSV");
  expect(out).toContain("Download results as CSV");
  expect(out).toContain("Expand table");
  expect(out).toContain("12 of 12 rows \u00b7 2 columns");
});

it("renders code with a language, highlighting, actions and a caption", () => {
  const out = html("```ts\nconst a: number = 1;\nexport default a;\n```");
  expect(out).toContain('class="md-card-label">ts<');
  expect(out).toContain("hljs-keyword");
  for (const label of ["Copy", "Wrap", "Save as file"]) expect(out).toContain(`aria-label="${label}"`);
  expect(out).toContain("ts \u00b7 2 lines");
  expect(codeFileName("python")).toBe("snippet.py");
  expect(codeCaption("", "x")).toBe("text \u00b7 1 line");
});

it("shows mermaid as a diagram source and a draft as an editable card", () => {
  expect(html("```mermaid\ngraph TD; A-->B\n```")).toContain(">Diagram<");
  const draft = html("```draft\nHi team,\nship it.\n```", { onInsert: () => {} });
  expect(draft).toContain("<textarea");
  expect(draft).toContain("Hi team,\nship it.");
  expect(draft).toContain("Use in message");
});

it("renders math as MathML and leaves money alone", () => {
  const out = html("Euler: $e^{i\\pi}+1=0$ costs $5.\n\n$$\n\\frac{a}{b}\n$$");
  expect(out).toContain("<math");
  expect(out).toContain("<mfrac>");
  expect(out).toContain("costs $5");
});

it("hides remote images behind Load image and never renders raw HTML", () => {
  const out = html('![chart](https://img.example.com/c.png)\n\n<img src="https://evil.example/x.png"><script>alert(1)</script>');
  expect(out).toContain("Load image");
  expect(out).toContain("img.example.com");
  expect(out).not.toMatch(/<img[^>]+https:/);
  expect(out).not.toContain("<script");
  expect(html("![dot](data:image/png;base64,AAAA)")).toContain('<img class="md-image" src="data:image/png;base64,AAAA"');
});

it("renders links, GitHub refs, mentions, spoilers, SHAs and file paths", () => {
  const sha = "0123456789abcdef0123456789abcdef01234567";
  const out = html(`See [docs](https://example.com/docs), acme/app#3, @Nova, ||secret||, ${sha}, src/app.ts and \`docs/x.md\`.`, { botNames: ["Nova"], onOpenFile: () => {} });
  expect(out).toContain('href="https://example.com/docs"');
  expect(out).toContain('href="https://github.com/acme/app/issues/3"');
  expect(out).toContain('class="md-mention">@Nova<');
  expect(out).toContain("Reveal spoiler");
  expect(out).toContain(">0123456<");
  expect(out).toContain('title="Open src/app.ts"');
  expect(out).toContain('title="Open docs/x.md"');
  expect(html("[x](javascript:alert(1))")).not.toContain("javascript:");
});

it("sets direction per block", () => {
  expect(html("שלום לכולם, מה שלומכם")).toContain('dir="rtl"');
  expect(html("Hello there")).toContain('dir="ltr"');
});

it("draws an unterminated fence as plain text while streaming", () => {
  const out = html("Done part.\n\n```python\ndef f(:\n", { streaming: true });
  expect(out).toContain("data-streaming");
  expect(out).toContain("def f(:");
  expect(out).not.toContain("hljs-keyword");
});

it("filters, sorts and exports table rows", () => {
  const cell = (text: string) => ({ node: text, text });
  const data: TableData = { header: [cell("Name"), cell("Score")], rows: [[cell("Ada"), cell("10")], [cell("Bo"), cell("9")], [cell("Cy"), cell("100")]] };
  expect(isLargeTable(data)).toBe(false);
  expect(viewRows(data, "", { column: 1, descending: false }).map((row) => row[0]!.text)).toEqual(["Bo", "Ada", "Cy"]);
  expect(viewRows(data, "b", null).map((row) => row[0]!.text)).toEqual(["Bo"]);
  expect(tableCsv(data)).toBe("Name,Score\nAda,10\nBo,9\nCy,100");
});

it("folds long text with Show more", () => {
  const long = "word ".repeat(80);
  expect(isLong(long)).toBe(true);
  expect(isLong("a\nb")).toBe(false);
  expect(isLong("1\n2\n3\n4\n5\n6\n7")).toBe(true);
  expect(foldText(long).length).toBeLessThanOrEqual(283);
  expect(renderToStaticMarkup(<Expandable text={long} />)).toContain("Show more");
  expect(renderToStaticMarkup(<Expandable text="short" />)).not.toContain("Show more");
});
