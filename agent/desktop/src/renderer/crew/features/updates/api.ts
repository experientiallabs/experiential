import { useEffect, useSyncExternalStore } from "react";
import type { UpdatesApi, UpdateStatus } from "../../../../main/crew-features/updates/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";

export const updates = crewFeature<UpdatesApi>("updates");
export const UPDATES = "updates";

/** Host errors arrive wrapped by Electron's invoke; keep the message. */
export const problemOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

let last: UpdateStatus | null = null;
let loading = false;
const listeners = new Set<() => void>();
function publish(next: UpdateStatus) { last = next; for (const listener of listeners) listener(); }
function load() {
  if (loading) return;
  loading = true;
  void updates.status().then(publish, () => {}).finally(() => { loading = false; });
}
/** Runs a host action and shows the status it returns. */
export function act(action: () => Promise<UpdateStatus>): Promise<void> { return action().then(publish); }

/** The updater's status, shared by every screen: read once, then pushed by the host. */
export function useUpdateStatus(): UpdateStatus | null {
  const status = useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => last);
  useEffect(() => { if (!last) load(); }, []);
  useCrewFeatureEvent(UPDATES, "changed", (payload) => { if (payload && typeof payload === "object") publish(payload as UpdateStatus); });
  return status;
}

const RELEASE_NOTES = "crew-updates-release-notes";
/** Opens the release notes dialog from anywhere (the account menu's What's new). */
export function requestReleaseNotes(): void { window.dispatchEvent(new Event(RELEASE_NOTES)); }
/** Calls `listener` each time someone asks for the release notes. */
export function onReleaseNotesRequest(listener: () => void): () => void {
  window.addEventListener(RELEASE_NOTES, listener);
  return () => window.removeEventListener(RELEASE_NOTES, listener);
}
