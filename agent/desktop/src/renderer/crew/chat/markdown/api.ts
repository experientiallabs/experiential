import { useEffect, useState } from "react";
import type { WebApi } from "../../../../crew-chat-web-types.js";
import { crewFeature } from "../../view.js";
import { t } from "../../locales/use-locale.js";

/** Host actions for links, remote images and saving snippets. */
export const webApi = crewFeature<WebApi>("chat");

/** Whether a flashed label is a success (a check mark replaces the button's icon). */
export function flashedDone(label: string | null): boolean {
  return label === t("chatui.flash.copied") || label === t("chatui.flash.saved");
}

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
  try { await window.desktop.copyText(text); return t("chatui.flash.copied"); } catch { return t("chatui.flash.copyFailed"); }
}

/** Saves text through the host save dialog; resolves to the label to flash, or null when cancelled. */
export async function saveText(name: string, text: string): Promise<string | null> {
  try { return (await webApi.saveText(name, text)) ? t("chatui.flash.saved") : null; } catch (error) { return error instanceof Error ? error.message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") : t("chatui.flash.saveFailed"); }
}
