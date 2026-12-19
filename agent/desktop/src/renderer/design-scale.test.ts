import { readdir, readFile } from "node:fs/promises";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

/**
 * The renderer's radii and type sizes stay on the token scale (docs: ui/UI.md, critique S7/S8).
 * Radii: 0, 6px / 10px (better: var(--radius-control) / var(--radius-surface)), or a value built from a
 * radius token; a circle (50% or 999px) only on round things (avatars, dots, marks, radios, thumbs).
 * Type: the scale (12 meta, 13 body, 14 ui, 16 heading, 20 title, 11 keycaps, 15 chat reading size),
 * as tokens or the same literals; anything else is listed below with its reason.
 */
const RENDERER = __dirname;

async function filesEnding(directory: string, pattern: RegExp): Promise<string[]> {
  const found: string[] = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) found.push(...await filesEnding(path, pattern));
    else if (pattern.test(entry.name) && !/\.test\.tsx?$/.test(entry.name)) found.push(path);
  }
  return found;
}
const cssFiles = (directory: string) => filesEnding(directory, /\.css$/);

/** Every declaration with the selector it sits under (nested at-rules flattened). */
function declarations(css: string): { selector: string; property: string; value: string }[] {
  const out: { selector: string; property: string; value: string }[] = [];
  const text = css.replace(/\/\*[\s\S]*?\*\//g, "");
  const rule = /([^{}]+)\{([^{}]*)\}/g;
  for (const match of text.matchAll(rule)) {
    const selector = match[1]!.trim().replace(/\s+/g, " ");
    for (const part of match[2]!.split(";")) {
      const colon = part.indexOf(":");
      if (colon < 0) continue;
      out.push({ selector, property: part.slice(0, colon).trim(), value: part.slice(colon + 1).replace(/!important/, "").trim() });
    }
  }
  return out;
}

const ROUND = /avatar|dot|face|mark|status|crop|badge|cursor|radio|thumb|swatch|switch|spot|unread|working|feed|storage-line i|settings-status i|account-copy i/;
const RADIUS_TOKEN = /^var\(--radius-(control|surface)\)$/;
/** Radii outside the rule, each with its reason. */
const RADIUS_ALLOWED = new Map<string, string>([
  [".crew-avatar[data-channel] | max(var(--radius-control), 16%)", "a channel's square avatar keeps its corners in proportion at 64px"],
]);

function radiusProblem(selector: string, value: string): string | null {
  if (RADIUS_ALLOWED.has(`${selector} | ${value}`)) return null;
  // calc(var(--radius-surface) - 1px): an inner corner one border inside a token radius.
  const parts = value.replace(/calc\([^)]*var\(--radius-(?:control|surface)\)[^)]*\)/g, "TOKEN").split(/\s+/);
  for (const part of parts) {
    if (part === "TOKEN" || part === "0" || part === "inherit" || part === "6px" || part === "10px" || RADIUS_TOKEN.test(part)) continue;
    if ((part === "50%" || part === "999px") && ROUND.test(selector)) continue;
    return part;
  }
  return null;
}

const SIZE_TOKEN = /^var\(--text-(kbd|meta|body|ui|heading|title|chat)\)$/;
const SIZE_LITERAL = new Set(["11px", "12px", "13px", "14px", "15px", "16px", "20px", "inherit"]);
/** Sizes outside the scale, each with its reason. */
const SIZE_ALLOWED = new Map<string, string>([
  [`.ui-avatar[data-size="20"] | 9px`, "initials scale with the circle"],
  [`.ui-avatar[data-size="64"] | 28px`, "initials scale with the circle"],
  [".md-code-inline | .86em", "inline code follows the text around it"],
  [".md-file | .86em", "a file path in prose follows the text around it"],
  [".md-root math | 1.05em", "math follows the text around it"],
  [`:root:is([data-crew-text="small"], [data-crew-text="large"]) :is(.crew-msg-bot-body, .crew-msg-bot-body .md-root) | var(--crew-chat-text)`, "the person's chat text size setting"],
  [`:root:is([data-crew-text="small"], [data-crew-text="large"]) .crew-msg .crew-bubble | var(--crew-bubble-text)`, "the person's chat text size setting"],
]);

function sizeOf(property: string, value: string): string | null {
  if (property === "font-size") return value;
  if (property !== "font") return null;
  // font: [weight] size[/line-height] family
  const match = value.match(/(?:^|\s)((?:var\(--[\w-]+\))|[\d.]+(?:px|em|rem))(?:\/|\s)/);
  return match ? match[1]! : null;
}

describe("renderer CSS stays on the design scale", () => {
  it("uses only token radii (circles only on round things)", async () => {
    const problems: string[] = [];
    for (const file of await cssFiles(RENDERER)) {
      for (const { selector, property, value } of declarations(await readFile(file, "utf8"))) {
        if (!/^border(-[a-z]+)*-radius$/.test(property)) continue;
        const bad = radiusProblem(selector, value);
        if (bad) problems.push(`${relative(RENDERER, file)}: ${selector} { ${property}: ${value} }`);
      }
    }
    expect(problems).toEqual([]);
  });
  it("uses only the type scale", async () => {
    const problems: string[] = [];
    for (const file of await cssFiles(RENDERER)) {
      for (const { selector, property, value } of declarations(await readFile(file, "utf8"))) {
        const size = sizeOf(property, value);
        if (!size || SIZE_TOKEN.test(size) || SIZE_LITERAL.has(size) || SIZE_ALLOWED.has(`${selector} | ${size}`)) continue;
        problems.push(`${relative(RENDERER, file)}: ${selector} { ${property}: ${value} }`);
      }
    }
    expect(problems).toEqual([]);
  });
  it("uses no off-scale radius or type utility in components", async () => {
    const problems: string[] = [];
    for (const file of await filesEnding(RENDERER, /\.tsx$/)) {
      const text = await readFile(file, "utf8");
      for (const match of text.matchAll(/\brounded-\[[^\]]+\]/g)) problems.push(`${relative(RENDERER, file)}: ${match[0]} (use rounded-control or rounded-surface)`);
      for (const match of text.matchAll(/\btext-\[([\d.]+)px\]/g)) if (!SIZE_LITERAL.has(`${match[1]}px`) || match[1] === "15") problems.push(`${relative(RENDERER, file)}: ${match[0]} (use a text-* token)`);
    }
    expect(problems).toEqual([]);
  });
  it("flags what it should", () => {
    expect(radiusProblem(".card", "4px")).toBe("4px");
    expect(radiusProblem(".chip", "999px")).toBe("999px");
    expect(radiusProblem(".crew-avatar", "999px")).toBeNull();
    expect(radiusProblem(".queue", "calc(var(--radius-surface) - 1px) calc(var(--radius-surface) - 1px) 0 0")).toBeNull();
    expect(sizeOf("font", "500 10px/1 var(--font-mono)")).toBe("10px");
    expect(sizeOf("font", "var(--text-meta)/1.5 var(--font-mono)")).toBe("var(--text-meta)");
  });
});
