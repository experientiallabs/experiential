import { useSyncExternalStore } from "react";
import { openSettings } from "../../../components/SettingsDialog.js";
import type { ReactNode } from "react";
import { defineSlot } from "../../slots/registry.js";
import type { ExportTarget, ImportCandidate } from "../../../../main/crew-features/share.js";

/** The sharing screen on top of the window: one at a time, opened from menus, the sidebar and Settings. */
export type ShareScreen =
  | { kind: "export"; target: ExportTarget }
  | { kind: "gallery" }
  /** `found`: several Crew files an install link named, to pick one from. */
  | { kind: "import"; found?: ImportCandidate[] }
  | { kind: "review"; token: string; from: "gallery" | "import" | "chat" }
  | { kind: "apps"; connector?: string }
  | { kind: "publish"; token: string } | { kind: "publish"; target: ExportTarget };

let current: ShareScreen | null = null;
const listeners = new Set<() => void>();

export function openShare(screen: ShareScreen | null): void {
  current = screen;
  for (const listener of listeners) listener();
}

export function useShareScreen(): ShareScreen | null {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => current);
}

/** Closes the sharing screen and opens Settings at Connectors. */
export function openConnectorSettings(): void {
  openShare(null);
  openSettings("connectors");
}

/** Rows other features add to the sidebar's Library section, after Templates and Apps (see `LibraryRow`). */
export const libraryRows = defineSlot<{ id: string; order?: number; render(): ReactNode }>("library row");
