import { useEffect, useState } from "react";
import { SettingsRow } from "./SettingsSections.js";
import { Switch } from "../ui/index.js";
import { t } from "../locale/use-locale.js";

/** "Keep commands in the chat's folder": one switch, saved at once. */
export function ShellConfinementSetting() {
  const text = { title: t("security.confine.title"), description: t("security.confine.description"), unavailable: t("security.confine.unavailable"), failed: t("security.confine.failed") };
  const [state, setState] = useState<{ enabled: boolean; available: boolean } | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => { void window.desktop.shellConfinement().then(setState, () => setProblem(text.failed)); }, []);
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
