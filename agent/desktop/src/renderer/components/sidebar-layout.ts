import { useSyncExternalStore } from "react";

/**
 * The window's panel sizes on this device: the sidebar's and the right panel's widths, and whether the
 * sidebar is a column of icons. Kept in local storage, so a relaunch opens the layout as it was left.
 */
export interface SavedLayout { left: number; right: number; icons: boolean }
const KEY = "desktop-layout";
export const LAYOUT_DEFAULTS: SavedLayout = { left: 240, right: 280, icons: false };

function read(): SavedLayout {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<SavedLayout>;
    const width = (value: unknown, fallback: number) => typeof value === "number" && Number.isFinite(value) && value >= 40 && value <= 4000 ? Math.round(value) : fallback;
    return { left: width(saved.left, LAYOUT_DEFAULTS.left), right: width(saved.right, LAYOUT_DEFAULTS.right), icons: saved.icons === true };
  } catch { return { ...LAYOUT_DEFAULTS }; }
}
let current: SavedLayout | null = null;
const listeners = new Set<() => void>();
export function savedLayout(): SavedLayout { return current ??= read(); }
export function saveLayout(change: Partial<SavedLayout>): void {
  const next = { ...savedLayout(), ...change };
  if (next.left === current?.left && next.right === current.right && next.icons === current.icons) return;
  current = next;
  try { localStorage.setItem(KEY, JSON.stringify(next)); } catch { /* Kept for this session. */ }
  for (const listener of listeners) listener();
}
/** Whether the sidebar shows as a column of icons, and a way to change it. */
export function useSidebarIcons(): [boolean, (on: boolean) => void] {
  const icons = useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => savedLayout().icons, () => false);
  return [icons, (on) => saveLayout({ icons: on })];
}
/** Cmd/Ctrl+\ and the Settings switch: the full sidebar or its icon column. */
export function toggleSidebarIcons(): void { saveLayout({ icons: !savedLayout().icons }); }
