import type { MermaidConfig } from "mermaid";

/** The app's color tokens resolved to concrete colors, for a drawing library that cannot read CSS variables. */
export interface DiagramPalette {
  dark: boolean;
  surface: string;
  surfaceSubtle: string;
  ink: string;
  muted: string;
  line: string;
  lineStrong: string;
  accent: string;
  accentSoft: string;
  danger: string;
}

/** A drawn diagram: a standalone SVG document and its natural size in CSS pixels. */
export interface RenderedDiagram { svg: string; width: number; height: number }

/** The diagram chunk's exports (`diagrams-entry.ts`); a type only, so crew.js never bundles mermaid. */
export type DiagramModule = typeof import("./diagrams-entry.js");

/** Where the app serves the diagram chunk. */
export const DIAGRAMS_PATH = "/diagrams.js";
/** Diagram text is drawn with system fonts: the SVG shows as an image, which cannot load the app's fonts. */
export const DIAGRAM_FONT = 'ui-sans-serif, -apple-system, "Segoe UI", system-ui, sans-serif';
/** Sources longer than this are shown as text only. */
export const DIAGRAM_MAX_CHARS = 50_000;

const TOKENS: Record<Exclude<keyof DiagramPalette, "dark">, string> = {
  surface: "--color-surface", surfaceSubtle: "--color-surface-subtle", ink: "--color-ink", muted: "--color-muted",
  line: "--color-line", lineStrong: "--color-line-strong", accent: "--color-accent", accentSoft: "--color-accent-soft", danger: "--color-danger",
};

type Rgba = [number, number, number, number];

/** Parses a computed CSS color: `rgb()`, `rgba()`, `color(srgb ...)` or `#rgb(a)`/`#rrggbb(aa)`. */
export function parseColor(value: string): Rgba | null {
  const text = value.trim().toLowerCase();
  const hex = /^#([0-9a-f]{3,8})$/.exec(text)?.[1];
  if (hex && [3, 4, 6, 8].includes(hex.length)) {
    const full = hex.length <= 4 ? [...hex].map((digit) => digit + digit).join("") : hex;
    const [r, g, b, a] = [0, 2, 4, 6].map((index) => parseInt(full.slice(index, index + 2) || "ff", 16));
    return [r!, g!, b!, a! / 255];
  }
  const srgb = /^color\(srgb\s+([\d.e-]+)\s+([\d.e-]+)\s+([\d.e-]+)(?:\s*\/\s*([\d.e-]+%?))?\)$/.exec(text);
  if (srgb) {
    const [r, g, b] = srgb.slice(1, 4).map((part) => Math.round(Number(part) * 255));
    return [r!, g!, b!, alpha(srgb[4])];
  }
  const rgb = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)$/.exec(text);
  if (rgb) return [Number(rgb[1]), Number(rgb[2]), Number(rgb[3]), alpha(rgb[4])];
  return null;
}

function alpha(part: string | undefined): number {
  if (part === undefined) return 1;
  return part.endsWith("%") ? Number(part.slice(0, -1)) / 100 : Number(part);
}

const hex2 = (value: number) => Math.max(0, Math.min(255, Math.round(value))).toString(16).padStart(2, "0");

/** `color` painted over `background`, as an opaque `#rrggbb` (mermaid derives shades and cannot blend alpha). */
export function opaque(color: string, background: string): string {
  const top = parseColor(color);
  const base = parseColor(background) ?? [255, 255, 255, 1];
  if (!top) return color;
  const [r, g, b, a] = top;
  return `#${hex2(r * a + base[0] * (1 - a))}${hex2(g * a + base[1] * (1 - a))}${hex2(b * a + base[2] * (1 - a))}`;
}

/** Reads the app's tokens as concrete colors, through a hidden probe element (so light-dark() resolves). */
export function readPalette(dark: boolean): DiagramPalette {
  const probe = document.createElement("span");
  probe.hidden = true;
  document.body.append(probe);
  try {
    const read = (token: string) => { probe.style.color = `var(${token})`; return getComputedStyle(probe).color; };
    const raw = Object.fromEntries(Object.entries(TOKENS).map(([key, token]) => [key, read(token)])) as Record<keyof typeof TOKENS, string>;
    const surface = opaque(raw.surface, dark ? "#000000" : "#ffffff");
    const resolved = Object.fromEntries(Object.entries(raw).map(([key, value]) => [key, opaque(value, surface)])) as Record<keyof typeof TOKENS, string>;
    return { dark, ...resolved, surface };
  } finally {
    probe.remove();
  }
}

/** Mermaid settings: strict security, SVG text labels (no HTML), our colors and fonts. */
export function diagramConfig(palette: DiagramPalette): MermaidConfig {
  const { surface, surfaceSubtle, ink, muted, line, lineStrong, accent, accentSoft, danger } = palette;
  return {
    startOnLoad: false,
    securityLevel: "strict",
    theme: "base",
    darkMode: palette.dark,
    htmlLabels: false,
    fontFamily: DIAGRAM_FONT,
    maxTextSize: DIAGRAM_MAX_CHARS,
    maxEdges: 500,
    suppressErrorRendering: true,
    markdownAutoWrap: true,
    flowchart: { useMaxWidth: false, curve: "basis", padding: 12 },
    sequence: { useMaxWidth: false },
    themeVariables: {
      darkMode: palette.dark, fontFamily: DIAGRAM_FONT, fontSize: "14px", dropShadow: "none", useGradient: false,
      background: surface, mainBkg: surfaceSubtle, primaryColor: surfaceSubtle, primaryTextColor: ink, primaryBorderColor: lineStrong,
      secondaryColor: accentSoft, secondaryTextColor: ink, secondaryBorderColor: accent,
      tertiaryColor: surface, tertiaryTextColor: ink, tertiaryBorderColor: line,
      lineColor: muted, textColor: ink, titleColor: ink, nodeBorder: lineStrong, nodeTextColor: ink,
      clusterBkg: surface, clusterBorder: line, edgeLabelBackground: surface, labelBackground: surface,
      noteBkgColor: accentSoft, noteTextColor: ink, noteBorderColor: accent,
      actorBkg: surfaceSubtle, actorBorder: lineStrong, actorTextColor: ink, actorLineColor: muted,
      signalColor: ink, signalTextColor: ink, labelBoxBkgColor: surfaceSubtle, labelBoxBorderColor: lineStrong, labelTextColor: ink,
      loopTextColor: ink, activationBkgColor: accentSoft, activationBorderColor: accent, sequenceNumberColor: surface,
      errorBkgColor: surface, errorTextColor: danger,
    },
  };
}

/** The width and height of an SVG `viewBox`, or null when it is missing or not positive. */
export function viewBoxSize(viewBox: string | null): { width: number; height: number } | null {
  const parts = (viewBox ?? "").trim().split(/[\s,]+/).map(Number);
  if (parts.length !== 4 || parts.some((part) => !Number.isFinite(part))) return null;
  const [, , width, height] = parts as [number, number, number, number];
  return width > 0 && height > 0 ? { width: Math.ceil(width), height: Math.ceil(height) } : null;
}

/** Gives a drawn SVG a fixed size from its viewBox so it can be shown as an image; null when it is not an SVG. */
export function sizedSvg(document: Document): RenderedDiagram | null {
  const root = document.documentElement;
  if (root.nodeName !== "svg" || document.getElementsByTagName("parsererror").length) return null;
  const size = viewBoxSize(root.getAttribute("viewBox"));
  if (!size) return null;
  root.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  root.setAttribute("width", String(size.width));
  root.setAttribute("height", String(size.height));
  root.removeAttribute("style");
  return { svg: new XMLSerializer().serializeToString(root), ...size };
}

/** An SVG as a data URL for an `<img>`: an image document runs no scripts and loads nothing from the network. */
export function svgDataUrl(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

let pending: Promise<DiagramModule> | null = null;

/**
 * Loads the diagram chunk once. The URL is computed, so esbuild leaves the import to run time instead
 * of bundling mermaid into crew.js. A failed load can be retried.
 */
export function loadDiagrams(load: (url: string) => Promise<unknown> = (url) => import(/* @vite-ignore */ url)): Promise<DiagramModule> {
  if (!pending) {
    const url = new URL(DIAGRAMS_PATH, globalThis.location?.href ?? "exp-code://app/").href;
    pending = load(url).then((module) => {
      if (typeof (module as Partial<DiagramModule>).renderDiagram !== "function") throw new Error("The diagram module is not valid.");
      return module as DiagramModule;
    });
    pending.catch(() => { pending = null; });
  }
  return pending;
}

/** For tests: forgets a loaded chunk. */
export function resetDiagramLoader(): void { pending = null; }
