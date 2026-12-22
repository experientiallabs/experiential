import { useEffect, useRef } from "react";
import { exposed, useDiscovery } from "./store.js";

/**
 * The right panel waits until a bot has done real work (a written file, a command); a new person sees
 * the chat at full width. The first time that happens the panel opens on Files, once: what changed,
 * right there, is its own explanation (no tip over the files it shows).
 * Returns whether the panel is held closed (DesktopLayout's `rightHeld`).
 */
export function usePanelExposure(openFiles: () => void): boolean {
  const discovery = useDiscovery();
  const files = exposed(discovery, "files");
  const before = useRef<boolean | null>(null);
  const open = useRef(openFiles);
  open.current = openFiles;
  useEffect(() => {
    if (!discovery) return;
    if (before.current === false && files) open.current();
    before.current = files;
  }, [discovery, files]);
  return !!discovery && !files;
}

