import { readdir, readFile } from "node:fs/promises";
import { join, relative } from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import { en } from "./en.js";
import { LANGUAGES, localeFor, messageKeys, packOf, resolveLocale, translate } from "./index.js";

const CREW = join(__dirname, "..");
const RENDERER = join(CREW, "..");
/** The classic variant's screens, outside crew/: its window and the components both variants share. */
async function classicSources(): Promise<string[]> {
  const components = join(RENDERER, "components");
  const files = (await readdir(components)).filter((name) => /\.tsx?$/.test(name) && !/\.test\.tsx?$/.test(name)).map((name) => join(components, name));
  return [join(RENDERER, "App.tsx"), ...files];
}
/**
 * Words that stay as they are in every language: product names, a sample bot name, and the classic
 * window's sample values (a command, a skill's command name, example URLs in its server form).
 */
const ALLOWED = new Set(["Crew", "exp-code", "Exp Desktop", "Exp Desktop Crew", "Nova", "?", "GITHUB_TOKEN", "Experiential", "Electron", "Chromium", "Node.js",
  "npx", "review-changes", "https://mcp.example.com/mcp", "http://127.0.0.1:33418/callback"]);
const TEXT_ATTRIBUTES = new Set(["aria-label", "title", "placeholder", "alt", "label", "aria-description"]);

async function sources(directory: string): Promise<string[]> {
  const result: string[] = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) { if (entry.name !== "locales") result.push(...await sources(path)); continue; }
    if (/\.(tsx?|ts)$/.test(entry.name) && !/\.(test|fixture)\.tsx?$/.test(entry.name)) result.push(path);
  }
  return result;
}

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

describe("Crew's text", () => {
  it("has no hard-coded English in Crew's screens", async () => {
    const problems: string[] = [];
    for (const file of await sources(CREW)) problems.push(...englishIn(file, await readFile(file, "utf8")));
    expect(problems).toEqual([]);
  });
  it("has no hard-coded English in the classic window and the shared components", async () => {
    const problems: string[] = [];
    for (const file of await classicSources()) problems.push(...englishIn(file, await readFile(file, "utf8")));
    expect(problems).toEqual([]);
  });
  it("uses only keys the English pack has", async () => {
    const missing: string[] = [];
    for (const file of [...await sources(CREW), ...await classicSources()]) {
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
  it("ships Dutch with every key of its own (a new key needs its Dutch text in nl/late.ts)", async () => {
    const { dutchMissing } = await import("./nl.js");
    expect(dutchMissing()).toEqual([]);
    expect(localeFor("nl-BE")).toBe("nl");
    expect(translate("nl", "hold.waiting", { count: 3 })).not.toBe(translate("en", "hold.waiting", { count: 3 }));
  });
  it("chooses plural forms and follows the system language", () => {
    expect(translate("en", "hold.waiting", { count: 1 })).toBe("1 message waits");
    expect(translate("en", "hold.waiting", { count: 3 })).toBe("3 messages wait");
    expect(localeFor("pt-PT")).toBe("pt-br");
    expect(localeFor("zh-Hant-TW")).toBe("zh-tw");
    expect(localeFor("zh-CN")).toBe("zh");
    expect(localeFor("sw-KE")).toBe("en");
    expect(resolveLocale("system", "de-AT")).toBe("de");
    expect(resolveLocale("fr", "de-AT")).toBe("fr");
  });
});
