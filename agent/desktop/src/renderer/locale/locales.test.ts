import { readdir, readFile } from "node:fs/promises";
import { join, relative } from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import { en } from "./packs/en.js";
import { LANGUAGES, localeFor, messageKeys, packOf, translate } from "./index.js";

const RENDERER = join(__dirname, "..");
/** The window's own screens: App.tsx, components/, chat/ and ui/. */
async function sources(): Promise<string[]> {
  const files = [join(RENDERER, "App.tsx")];
  for (const folder of ["components", "chat", "ui"]) {
    const directory = join(RENDERER, folder);
    files.push(...(await readdir(directory)).filter((name) => /\.tsx?$/.test(name) && !/\.test\.tsx?$/.test(name) && name !== "test-helpers.tsx").map((name) => join(directory, name)));
  }
  return files;
}
/** Words that stay as they are in every language: product names and the server form's sample values. */
const ALLOWED = new Set(["Exp Desktop", "exp-code", "?", "GITHUB_TOKEN", "Experiential", "Electron", "Chromium", "Node.js",
  "npx", "review-changes", "https://mcp.example.com/mcp", "http://127.0.0.1:33418/callback"]);
const TEXT_ATTRIBUTES = new Set(["aria-label", "title", "placeholder", "alt", "label", "aria-description"]);

/** Hard-coded English a person would see: JSX text and text attributes written as literals. */
function englishIn(file: string, text: string): string[] {
  const found: string[] = [];
  const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, file.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
  const words = (value: string) => /[A-Za-z]{2,}/.test(value) && !ALLOWED.has(value.trim());
  const visit = (node: ts.Node) => {
    if (ts.isJsxText(node) && words(node.text)) found.push(node.text.trim());
    if (ts.isJsxAttribute(node) && TEXT_ATTRIBUTES.has(node.name.getText()) && node.initializer) {
      const value = node.initializer;
      if (ts.isStringLiteral(value) && words(value.text)) found.push(`${node.name.getText()}="${value.text}"`);
      if (ts.isJsxExpression(value) && value.expression && (ts.isStringLiteral(value.expression) || ts.isNoSubstitutionTemplateLiteral(value.expression)) && words(value.expression.text)) found.push(`${node.name.getText()}={"${value.expression.text}"}`);
    }
    ts.forEachChild(node, visit);
  };
  visit(source);
  return found.map((entry) => `${relative(RENDERER, file)}: ${entry}`);
}

describe("the window's text", () => {
  it("has no hard-coded English in the window's screens", async () => {
    const problems: string[] = [];
    for (const file of await sources()) problems.push(...englishIn(file, await readFile(file, "utf8")));
    expect(problems).toEqual([]);
  });
  it("uses only keys the English pack has", async () => {
    const missing: string[] = [];
    for (const file of await sources()) {
      for (const match of (await readFile(file, "utf8")).matchAll(/\bt\(\s*"([a-zA-Z][\w.]*)"/g)) {
        const key = match[1]!;
        if (!Object.hasOwn(en, key) && !Object.hasOwn(en, `${key}.other`)) missing.push(`${relative(RENDERER, file)}: ${key}`);
      }
    }
    expect(missing).toEqual([]);
  });
  it("ships every language with every key, its placeholders, and text of its own", () => {
    for (const { code } of LANGUAGES) {
      const pack = packOf(code) as Record<string, string>;
      for (const key of messageKeys()) {
        expect(typeof pack[key], `${code} ${key}`).toBe("string");
        const names = (value: string) => [...value.matchAll(/\{(\w+)\}/g)].map((match) => match[1]).sort();
        expect(names(pack[key]!), `${code} ${key}`).toEqual(names(en[key]));
      }
      if (code === "en") continue;
      // Most text differs from English; names, numbers and product words may match.
      const same = messageKeys().filter((key) => pack[key] === en[key]).length;
      expect(same / messageKeys().length, `${code} is mostly untranslated`).toBeLessThan(0.25);
    }
  });
  it("chooses plural forms and follows the system language", () => {
    expect(translate("en", "chatui.composer.queuedCount", { count: 1 })).toBe("1 queued message");
    expect(translate("en", "chatui.composer.queuedCount", { count: 3 })).toBe("3 queued messages");
    expect(localeFor("pt-PT")).toBe("pt-br");
    expect(localeFor("zh-Hant-TW")).toBe("zh-tw");
    expect(localeFor("zh-CN")).toBe("zh");
    expect(localeFor("sw-KE")).toBe("en");
    expect(localeFor("de-AT")).toBe("de");
  });
});
