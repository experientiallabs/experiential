import { useEffect, useState } from "react";
import type { WebApi } from "../../../../crew-chat-web-types.js";
import { crewFeature } from "../../view.js";

/** Host actions for links, remote images and saving snippets. */
export const webApi = crewFeature<WebApi>("chat");

/** A short-lived label for a button that copies or saves ("Copied", "Saved"), reset after two seconds. */
export function useFlash(): [string | null, (label: string) => void] {
  const [label, setLabel] = useState<string | null>(null);
  useEffect(() => {
    if (!label) return;
    const timer = setTimeout(() => setLabel(null), 2000);
    return () => clearTimeout(timer);
  }, [label]);
  return [label, setLabel];
}

/** Copies text through the app; resolves to the label to flash. */
export async function copyText(text: string): Promise<string> {
  try { await window.desktop.copyText(text); return "Copied"; } catch { return "Could not copy"; }
}

/** Saves text through the host save dialog; resolves to the label to flash, or null when cancelled. */
export async function saveText(name: string, text: string): Promise<string | null> {
  try { return (await webApi.saveText(name, text)) ? "Saved" : null; } catch (error) { return error instanceof Error ? error.message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") : "Could not save"; }
}
