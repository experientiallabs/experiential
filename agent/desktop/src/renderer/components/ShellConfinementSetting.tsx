import { useEffect, useState } from "react";
import { SettingsRow } from "./SettingsSections.js";

/** The words the setting shows; the classic window passes English, Crew its translation. */
export interface ShellConfinementText { title: string; description: string; unavailable: string; failed: string }

export const SHELL_CONFINEMENT_EN: ShellConfinementText = {
  title: "Keep commands in the chat's folder",
  description: "Commands may write only in the chat's folder and temporary folders (macOS sandbox). Writes elsewhere, like a package cache in your home folder, fail. Off by default.",
  unavailable: "Not available on this computer: it needs macOS. Commands are refused while it is on.",
  failed: "Could not change the setting. Try again.",
};

/** "Keep commands in the chat's folder": one switch, saved at once. */
export function ShellConfinementSetting({ text }: { text: ShellConfinementText }) {
  const [state, setState] = useState<{ enabled: boolean; available: boolean } | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => { void window.desktop.shellConfinement().then(setState, () => setProblem(text.failed)); }, [text.failed]);
  async function change(enabled: boolean) {
    setProblem("");
    // Shown at once; a failed save reads back what is really saved.
    setState((current) => current && { ...current, enabled });
    try { setState(await window.desktop.shellConfinement(enabled)); }
    catch { setProblem(text.failed); setState(await window.desktop.shellConfinement().catch(() => null)); }
  }
  return <SettingsRow title={text.title} description={state && !state.available ? `${text.description} ${text.unavailable}` : text.description}>
    <span className="flex flex-col items-end gap-1">
      <input type="checkbox" role="switch" className="browser-access-switch" aria-label={text.title} checked={state?.enabled === true} disabled={!state}
        onChange={(event) => void change(event.target.checked)} />
      {problem && <span role="alert" className="text-xs text-danger">{problem}</span>}
    </span>
  </SettingsRow>;
}
