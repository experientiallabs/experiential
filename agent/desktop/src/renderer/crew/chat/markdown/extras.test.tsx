import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { diagramConfig, loadDiagrams, opaque, parseColor, resetDiagramLoader, svgDataUrl, viewBoxSize, type DiagramPalette } from "./diagram.js";
import { DiagramCard, diagramAlt } from "./DiagramCard.js";
import { HtmlPreview, htmlFileName, PREVIEW_CSP, previewDocument } from "./HtmlPreview.js";
import { githubRefTitle } from "./Inline.js";
import { RichMarkdown, urlTransform } from "./RichMarkdown.js";

beforeEach(() => { vi.stubGlobal("window", { desktop: { crew: { invoke: vi.fn(async () => undefined) }, copyText: vi.fn(async () => {}) } }); });
afterEach(() => { vi.unstubAllGlobals(); resetDiagramLoader(); });

const palette: DiagramPalette = { dark: true, surface: "#1a1a1a", surfaceSubtle: "#232323", ink: "#f2f2f2", muted: "#b3b3b3", line: "#313131", lineStrong: "#484848", accent: "#b6f7c8", accentSoft: "#32403a", danger: "#f87171" };

it("parses computed colors and flattens alpha over a background", () => {
  expect(parseColor("rgb(10, 20, 30)")).toEqual([10, 20, 30, 1]);
  expect(parseColor("rgba(255, 255, 255, 0.14)")).toEqual([255, 255, 255, 0.14]);
  expect(parseColor("rgb(255 255 255 / 24%)")).toEqual([255, 255, 255, 0.24]);
  expect(parseColor("color(srgb 1 0 0 / 0.5)")).toEqual([255, 0, 0, 0.5]);
  expect(parseColor("#abc")).toEqual([170, 187, 204, 1]);
  expect(parseColor("light-dark(#fff, #000)")).toBeNull();
  expect(opaque("rgba(255, 255, 255, 0.5)", "#000000")).toBe("#808080");
  expect(opaque("rgb(22, 138, 73)", "#ffffff")).toBe("#168a49");
  expect(opaque("oops", "#000")).toBe("oops");
});

it("configures mermaid strictly with SVG labels and our colors", () => {
  const config = diagramConfig(palette);
  expect(config.securityLevel).toBe("strict");
  expect(config.htmlLabels).toBe(false);
  expect(config.startOnLoad).toBe(false);
  expect(config.darkMode).toBe(true);
  expect(config.themeVariables).toMatchObject({ primaryTextColor: "#f2f2f2", lineColor: "#b3b3b3", background: "#1a1a1a" });
});

it("sizes an SVG from its viewBox and encodes it as an image URL", () => {
  expect(viewBoxSize("0 0 120.4 80")).toEqual({ width: 121, height: 80 });
  expect(viewBoxSize("-8 -8 100,50")).toEqual({ width: 100, height: 50 });
  for (const bad of [null, "", "0 0 0 10", "0 0 a 1", "0 0 10"]) expect(viewBoxSize(bad)).toBeNull();
  expect(svgDataUrl('<svg a="1#"/>')).toBe("data:image/svg+xml;charset=utf-8,%3Csvg%20a%3D%221%23%22%2F%3E");
});

it("loads the diagram chunk once from the app and retries after a failure", async () => {
  const module = { renderDiagram: vi.fn() };
  const load = vi.fn(async () => module);
  expect(await loadDiagrams(load)).toBe(module);
  await loadDiagrams(load);
  expect(load).toHaveBeenCalledTimes(1);
  expect(load).toHaveBeenCalledWith("exp-code://app/diagrams.js");
  resetDiagramLoader();
  const failing = vi.fn(async () => { throw new Error("offline"); });
  await expect(loadDiagrams(failing)).rejects.toThrow("offline");
  await expect(loadDiagrams(async () => ({}))).rejects.toThrow(/not valid/);
  expect(await loadDiagrams(load)).toBe(module);
});

it("shows a diagram card that waits for the drawing, with source actions", () => {
  const out = renderToStaticMarkup(<DiagramCard code={"graph TD\n  A --> B"} />);
  expect(out).toContain("Drawing diagram...");
  expect(out).toContain("Show source");
  expect(out).toContain('aria-label="Copy source"');
  const long = renderToStaticMarkup(<DiagramCard code={`graph TD\n${"A-->B\n".repeat(10_000)}`} />);
  expect(long).toContain("Diagram could not be rendered");
  expect(long).toContain("A--&gt;B");
  expect(diagramAlt("sequenceDiagram\n A->>B: hi")).toBe("Sequence diagram");
  expect(diagramAlt("graph LR")).toBe("Flowchart diagram");
  expect(diagramAlt("stateDiagram-v2")).toBe("State diagram");
});

it("previews HTML in a frame with no scripts, same origin or network", () => {
  const doc = previewDocument('<meta http-equiv="refresh" content="0;url=https://x.example"><META HTTP-EQUIV=Content-Security-Policy content="x"><p>Hi</p>');
  expect(doc.startsWith("<!doctype html><meta charset=\"utf-8\"><meta http-equiv=\"Content-Security-Policy\"")).toBe(true);
  expect(doc).toContain(PREVIEW_CSP);
  expect(doc).not.toMatch(/refresh|content="x"/i);
  expect(doc).toContain("<p>Hi</p>");
  const out = renderToStaticMarkup(<HtmlPreview html="<h1>Report</h1>" title="report.html" />);
  expect(out).toContain('sandbox=""');
  expect(out).not.toMatch(/allow-scripts|allow-same-origin/);
  expect(out).toContain("srcDoc=\"&lt;!doctype html&gt;");
  expect(out).toContain('title="Preview of report.html"');
  expect(out).toContain("Save a copy");
  const source = renderToStaticMarkup(<HtmlPreview html="<h1>Report</h1>" initialView="source" />);
  expect(source).not.toContain("<iframe");
  expect(source).toContain("hljs");
  expect(htmlFileName("Report")).toBe("Report.html");
  expect(htmlFileName("a/b.htm")).toBe("a_b.htm");
  expect(htmlFileName(undefined)).toBe("page.html");
});

it("renders html fences as a preview card on its source view and mermaid fences as diagrams", () => {
  const out = renderToStaticMarkup(<RichMarkdown content={"```html\n<b>x</b>\n```\n\n```mermaid\ngraph TD\nA-->B\n```"} conversationId="c" />);
  expect(out).toContain("md-html");
  expect(out).toContain(">Preview</button>");
  expect(out).toContain("md-diagram");
});

it("keeps app-settings links and opens known sections only", () => {
  expect(urlTransform("exp-code://settings/connectors", "href", {} as never)).toBe("exp-code://settings/connectors");
  expect(urlTransform("exp-code://app/index.html", "href", {} as never)).toBe("");
  expect(urlTransform("exp-code://settings/connectors", "src", {} as never)).toBe("");
  const out = renderToStaticMarkup(<RichMarkdown content={"Open [Connectors](exp-code://settings/connectors) or [this](exp-code://settings/nowhere)."} conversationId="c" />);
  expect(out).toMatch(/<button type="button" class="md-link md-settings-link" title="Open in Settings">.*Connectors<\/button>/);
  expect(out).toContain('title="This settings page does not exist">this</span>');
});

it("labels GitHub numbers neutrally until GitHub says which they are", () => {
  expect(githubRefTitle(12, "issues", null)).toBe("#12");
  expect(githubRefTitle(12, "pull", null)).toBe("Pull request 12");
  expect(githubRefTitle(12, "issues", { kind: "pull", title: "x", state: "open" })).toBe("Pull request 12");
  expect(githubRefTitle(12, "issues", { kind: "issue", title: "x", state: "closed" })).toBe("Issue 12");
});
