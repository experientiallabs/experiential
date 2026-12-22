import { useSyncExternalStore } from "react";
import type { FilesRootKey } from "../../../../main/crew-features/files-types.js";

/**
 * Which part of the Files page is open, shared by the sidebar entry, the profile tabs and the page,
 * and a message waiting to be put in a chat's message box once that chat is open.
 */

export type FilesPlace = { root: FilesRootKey; folder: string; path: string | null } | { root: "activity"; folder: ""; path: null }
  /** Every bot's folder at once; `only` narrows it to one bot, `fileRoot` is the open file's folder. */
  | { root: "bots"; folder: ""; path: string | null; fileRoot: FilesRootKey | null; only: string | null };
export interface FilesPageState { open: boolean; place: FilesPlace; pending: { chatKey: string; text: string; commentId: string; label: string } | null }

let state: FilesPageState = { open: false, place: { root: "team", folder: "", path: null }, pending: null };
const listeners = new Set<() => void>();

function set(next: Partial<FilesPageState>): void {
  state = { ...state, ...next };
  for (const listener of listeners) listener();
}

export const filesPage = {
  get: () => state,
  subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener); }; },
  /** Opens the page at a folder (and a file of it). */
  open(root: FilesPlace["root"], path: string | null = null, folder = "") {
    set({ open: true, place: root === "activity" ? { root, folder: "", path: null } : root === "bots" ? { root, folder: "", path: null, fileRoot: null, only: null } : { root, folder, path } });
  },
  go(place: FilesPlace) { set({ place }); },
  close() { set({ open: false }); },
  queue(pending: FilesPageState["pending"]) { set({ pending }); },
};

export function useFilesPage(): FilesPageState {
  return useSyncExternalStore(filesPage.subscribe, filesPage.get);
}
