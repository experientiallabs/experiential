import { Monitor, Moon, Sun } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { AppearancePreference } from "../../shared.js";

const choices = [
  { value: "system", label: "System", Icon: Monitor },
  { value: "light", label: "Light", Icon: Sun },
  { value: "dark", label: "Dark", Icon: Moon },
] as const;

export function AppearancePicker() {
  const [preference, setPreference] = useState<AppearancePreference | null>(null);
  const [problem, setProblem] = useState("");
  const revision = useRef(0);

  useEffect(() => {
    let mounted = true;
    void window.desktop.appearance().then(
      (saved) => { if (mounted) setPreference(saved); },
      () => { if (mounted) setProblem("Could not read the saved appearance."); },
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
        setProblem("Could not save the appearance. Try again.");
      }
    }
  }

  return <fieldset className="mb-4" disabled={preference === null && !problem}>
    <legend className="mb-1.5 text-[11px] font-medium text-muted">Appearance</legend>
    <div className="appearance-options">
      {choices.map(({ value, label, Icon }) => <label key={value} className="appearance-choice">
        <input type="radio" name="appearance" value={value} checked={preference === value} onChange={() => void choose(value)} />
        <span><Icon aria-hidden="true" size={13} />{label}</span>
      </label>)}
    </div>
    {problem && <p role="alert" className="mt-2 text-xs text-danger">{problem}</p>}
  </fieldset>;
}
