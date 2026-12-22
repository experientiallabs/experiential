import { useEffect, useRef, useState } from "react";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { Nudge } from "./Nudge.js";
import { exposed, useDiscovery } from "./store.js";

/** The panel opened on Files on its own in this window (its hint follows once). */
let openedForFiles = false;

/**
 * The right panel waits until a bot has done real work (a written file, a command); a new person sees
 * the chat at full width. The first time that happens the panel opens on Files, once.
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
    if (before.current === false && files) { openedForFiles = true; open.current(); }
    before.current = files;
  }, [discovery, files]);
  return !!discovery && !files;
}

/** "What Nova changed shows here." on the panel's Files tab, the first time the panel opens by itself. */
export function PanelNudge({ view }: { view: CrewView }) {
  const t = useT();
  const files = exposed(useDiscovery(), "files");
  const [target, setTarget] = useState<Element | null>(null);
  useEffect(() => {
    if (!files || !openedForFiles || !view.bot) { setTarget(null); return; }
    const timer = setTimeout(() => setTarget(document.querySelector(".crew-bp-tabs [role='tab'][aria-selected='true']")), 400);
    return () => clearTimeout(timer);
  }, [files, view.bot?.id]);
  return <Nudge id="panel" target={target} when={!!target} text={t("discovery.nudgePanel", { name: view.bot?.name ?? "" })} />;
}
