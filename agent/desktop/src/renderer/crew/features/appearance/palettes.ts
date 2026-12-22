import type { CustomTheme } from "../../../../main/crew-features/appearance/theme.js";

/**
 * More palettes for the theme browser, each a light and dark pair of the app's own color tokens. A
 * palette is applied as the custom theme (so it can be edited, exported and undone like any other).
 * `id` names the locale key `appearance.palette.<id>`.
 */
export interface Palette { id: string; tokens: CustomTheme["tokens"] }

const pair = (light: string, dark: string) => `light-dark(${light}, ${dark})`;
function palette(id: string, colors: { background: [string, string]; surface: [string, string]; subtle: [string, string]; line: [string, string]; ink: [string, string]; muted: [string, string]; accent: [string, string]; soft: [string, string] }): Palette {
  return { id, tokens: {
    "--color-background": pair(...colors.background),
    "--color-surface": pair(...colors.surface),
    "--color-surface-subtle": pair(...colors.subtle),
    "--color-hover": pair(colors.subtle[0], "rgb(255 255 255 / .07)"),
    "--color-line": pair(...colors.line),
    "--color-line-strong": pair(colors.muted[0], "rgb(255 255 255 / .24)"),
    "--color-ink": pair(...colors.ink),
    "--color-muted": pair(...colors.muted),
    "--color-accent": pair(...colors.accent),
    "--color-on-accent": pair("#ffffff", colors.background[1]),
    "--color-accent-soft": pair(...colors.soft),
  } };
}

export const PALETTES: readonly Palette[] = [
  palette("forest", { background: ["#f2f5f1", "#111612"], surface: ["#fbfdfa", "#181f19"], subtle: ["#e7ede5", "#222b23"], line: ["#dce4d9", "#2c362d"], ink: ["#1b261d", "#e6eee4"], muted: ["#5b6b5d", "#a3b3a4"], accent: ["#2f6b3c", "#8fd19e"], soft: ["#e1efe3", "#1f3524"] }),
  palette("ocean", { background: ["#f1f5f8", "#0f151b"], surface: ["#fafcfe", "#151d25"], subtle: ["#e5edf3", "#1f2a34"], line: ["#d8e3ec", "#29353f"], ink: ["#14212c", "#e3ecf3"], muted: ["#566a7a", "#9fb2c2"], accent: ["#1f5f8f", "#8cc3ec"], soft: ["#deebf5", "#1b3346"] }),
  palette("rose", { background: ["#f8f2f3", "#1a1214"], surface: ["#fefbfb", "#22191b"], subtle: ["#f0e5e7", "#2d2124"], line: ["#e9dadd", "#382a2e"], ink: ["#2c191d", "#f2e4e7"], muted: ["#7a5d63", "#c3a7ad"], accent: ["#a13a52", "#f0a1b3"], soft: ["#f6e0e5", "#40222a"] }),
  palette("plum", { background: ["#f5f2f8", "#15111b"], surface: ["#fcfbfe", "#1d1824"], subtle: ["#ebe5f2", "#28212f"], line: ["#e0d8ea", "#332a3c"], ink: ["#211a2c", "#ebe4f3"], muted: ["#665a77", "#b1a5c2"], accent: ["#6a3fa0", "#c7a6f0"], soft: ["#ece2f7", "#2f2343"] }),
  palette("sand", { background: ["#f7f4ee", "#18160f"], surface: ["#fefdf9", "#211e16"], subtle: ["#eeeadf", "#2b281e"], line: ["#e5dfd1", "#363226"], ink: ["#29251a", "#efe9da"], muted: ["#756d58", "#bbb29b"], accent: ["#8a6a12", "#e6c66f"], soft: ["#f3ecd6", "#3a321b"] }),
  palette("slate", { background: ["#f2f3f5", "#101215"], surface: ["#fbfbfc", "#181a1e"], subtle: ["#e7e9ed", "#22252a"], line: ["#dcdfe4", "#2c3036"], ink: ["#1a1d22", "#e5e7eb"], muted: ["#5d636d", "#a3a9b3"], accent: ["#3f4a5c", "#b9c3d3"], soft: ["#e3e7ee", "#262c36"] }),
  palette("mint", { background: ["#f0f7f5", "#0f1715"], surface: ["#fafefd", "#16201d"], subtle: ["#e2efeb", "#1f2c28"], line: ["#d5e6e1", "#293833"], ink: ["#152520", "#e2f0eb"], muted: ["#55706a", "#9fbdb5"], accent: ["#137a66", "#7fdcc6"], soft: ["#d9f0ea", "#163a32"] }),
  palette("ember", { background: ["#f8f3ef", "#19120f"], surface: ["#fefbf9", "#221915"], subtle: ["#f0e6df", "#2d221d"], line: ["#e9dbd1", "#392b25"], ink: ["#2b1c15", "#f3e6de"], muted: ["#7a6155", "#c3aa9d"], accent: ["#b04a1c", "#f5a27a"], soft: ["#f7e3d8", "#43271b"] }),
];
