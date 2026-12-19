import { Monitor, Moon, Sun } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { AppearancePreference } from "../../shared.js";
import { Segmented, SettingsRow } from "../ui/index.js";
import { useSheetText } from "./settings-text.js";

/** Light, dark or the system's choice: one settings row with a segmented control. */
export function AppearancePicker() {
  const text = useSheetText();
  const [preference, setPreference] = useState<AppearancePreference | null>(null);
  const [problem, setProblem] = useState("");
  const revision = useRef(0);

  useEffect(() => {
    let mounted = true;
    void window.desktop.appearance().then(
      (saved) => { if (mounted) setPreference(saved); },
      () => { if (mounted) setProblem(text.appearanceReadProblem); },
    );
    return () => { mounted = false; };
  }, []);

  async function choose(next: AppearancePreference) {
    const request = ++revision.current;
    setPreference(next);
    setProblem("");
    try {
      await window.desktop.appearance(next);
    } catch {
      const saved = await window.desktop.appearance().catch(() => null);
      if (revision.current === request) {
        setPreference(saved);
        setProblem(text.appearanceSaveProblem);
      }
    }
  }

  const loading = preference === null && !problem;
  return <SettingsRow title={text.appearance} description={<>{text.appearanceHint}{problem && <span role="alert" className="settings-appearance-problem">{problem}</span>}</>}>
    {/* No choice is marked until the saved one is read, so a click on any of them is never a no-op. */}
    <Segmented<AppearancePreference | ""> label={text.appearance} value={preference ?? ""} onChange={(next) => { if (next) void choose(next); }} options={[
      { value: "system", label: text.appearanceSystem, icon: <Monitor size={13} />, disabled: loading },
      { value: "light", label: text.appearanceLight, icon: <Sun size={13} />, disabled: loading },
      { value: "dark", label: text.appearanceDark, icon: <Moon size={13} />, disabled: loading },
    ]} />
  </SettingsRow>;
}
