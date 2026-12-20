import { useEffect, useState } from "react";
import { SettingsRow } from "./SettingsSections.js";
import { Switch } from "../ui/index.js";

const text = {
  title: "Keep commands in the chat's folder",
  description: "Writes outside the chat's folder and temporary folders fail.",
  unavailable: "Not available on this computer: it needs macOS. Commands are refused while it is on.",
  failed: "Could not change the setting. Try again.",
};

/** "Keep commands in the chat's folder": one switch, saved at once. */
export function ShellConfinementSetting() {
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
      <Switch label={text.title} checked={state?.enabled === true} disabled={!state} onChange={(event) => void change(event.target.checked)} />
      {problem && <span role="alert" className="text-xs text-danger">{problem}</span>}
    </span>
  </SettingsRow>;
}
