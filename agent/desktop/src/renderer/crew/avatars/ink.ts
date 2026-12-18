import type { CrewColor, CrewFinish, CrewInk } from "../../../crew-types.js";

/**
 * Each bot color's light-theme and dark-theme arm. Mirrors the `.crew-avatar[data-color]` lines of
 * crew.css (ink.test.ts fails when the two drift); the face ink is chosen from these.
 */
export const avatarColors: Record<CrewColor, { light: string; dark: string }> = {
  green: { light: "#168a49", dark: "#b6f7c8" },
  blue: { light: "#2563c9", dark: "#a9c8ff" },
  violet: { light: "#6d4bc4", dark: "#cbb8ff" },
  amber: { light: "#a35d00", dark: "#ffd28a" },
  rose: { light: "#be3455", dark: "#ffb3c4" },
  slate: { light: "#4b5563", dark: "#cfd5dd" },
  teal: { light: "#0f7c78", dark: "#9fe8e1" },
  coral: { light: "#b8452a", dark: "#ffbfa8" },
  cyan: { light: "#0a7491", dark: "#a3e4f5" },
  pink: { light: "#b02f87", dark: "#ffb8e6" },
  lime: { light: "#4f7a00", dark: "#d2f28a" },
  indigo: { light: "#4a50c8", dark: "#bfc3ff" },
};

export const LIGHT_INK = "#ffffff";
export const DARK_INK = "#0a0a0a";

/** WCAG relative luminance of a #rrggbb color. */
export function luminance(hex: string): number {
  const channel = (offset: number) => {
    const value = parseInt(hex.slice(offset, offset + 2), 16) / 255;
    return value <= 0.03928 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
}

export function contrast(a: string, b: string): number {
  const [x, y] = [luminance(a), luminance(b)];
  return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05);
}

/**
 * Fills darker than this take light ink. Above the pure-contrast crossover (about 0.18) on purpose:
 * mid-tone fills such as the green light arm keep the white ink their initials already wear.
 */
export const LIGHT_INK_BELOW = 0.3;

/** The ink a face wears on a fill: light on a dark fill, dark on a light one. */
export function inkOn(hex: string): "light" | "dark" {
  return luminance(hex) < LIGHT_INK_BELOW ? "light" : "dark";
}

const inkValue = (ink: "light" | "dark") => (ink === "light" ? LIGHT_INK : DARK_INK);

/**
 * The CSS color of a shape's face. Auto picks per theme arm by luminance; an outlined shape's face
 * sits on the surface, so auto draws it in the bot's color there.
 */
export function faceInk(color: CrewColor, ink: CrewInk, finish: CrewFinish): string {
  switch (ink) {
    case "light":
    case "dark":
      return inkValue(ink);
    case "auto": {
      if (finish === "line") return "var(--avatar)";
      const arms = avatarColors[color] ?? avatarColors.green;
      return `light-dark(${inkValue(inkOn(arms.light))}, ${inkValue(inkOn(arms.dark))})`;
    }
  }
}
