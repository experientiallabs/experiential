/** The Crew window's size and place, kept between launches and put back on a screen that exists. */

export interface Rect { x: number; y: number; width: number; height: number }
export interface WindowState extends Rect { maximized: boolean }

export const WINDOW_FILE = "window.json";
export const MIN_SIZE = { width: 780, height: 600 };

/** A saved state, or null when the file is missing or not one. */
export function parseWindowState(value: unknown): WindowState | null {
  if (!value || typeof value !== "object") return null;
  const saved = value as Record<string, unknown>;
  const numbers = [saved.x, saved.y, saved.width, saved.height];
  if (!numbers.every((entry) => typeof entry === "number" && Number.isFinite(entry))) return null;
  return { x: Math.round(saved.x as number), y: Math.round(saved.y as number), width: Math.round(saved.width as number), height: Math.round(saved.height as number), maximized: saved.maximized === true };
}

/** Fits saved bounds inside a display's work area: never smaller than the minimum, never off screen. */
export function clampBounds(saved: Rect, area: Rect, min = MIN_SIZE): Rect {
  const width = Math.min(Math.max(saved.width, min.width), area.width);
  const height = Math.min(Math.max(saved.height, min.height), area.height);
  const x = Math.min(Math.max(saved.x, area.x), area.x + area.width - width);
  const y = Math.min(Math.max(saved.y, area.y), area.y + area.height - height);
  return { x, y, width, height };
}
