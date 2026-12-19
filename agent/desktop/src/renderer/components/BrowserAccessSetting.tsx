import { useEffect, useId, useState } from "react";
import { SettingsRow, Switch } from "../ui/index.js";
import { useSheetText } from "./settings-text.js";

/** Chrome tab-group access: a switch row, and once it is on, how to set up the extension. */
export function BrowserAccessSetting() {
  const text = useSheetText();
  const id = useId();
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let mounted = true;
    void window.desktop.browserAccess().then(
      (value) => { if (mounted) setEnabled(value); },
      () => { if (mounted) setError(text.browserReadProblem); },
    );
    return () => { mounted = false; };
  }, []);

  async function change(value: boolean) {
    setEnabled(value);
    setSaving(true);
    setError("");
    try {
      setEnabled(await window.desktop.browserAccess(value));
    } catch {
      setEnabled(await window.desktop.browserAccess().catch(() => null));
      setError(text.browserSaveProblem);
    } finally {
      setSaving(false);
    }
  }

  return <>
    <SettingsRow title={text.browserAccess} description={text.browserAccessHint} controlId={id}>
      <Switch id={id} checked={enabled === true} disabled={enabled === null || saving} onChange={(event) => void change(event.target.checked)} />
    </SettingsRow>
    {(enabled || error) && <div className="settings-row settings-row-stack settings-browser-setup">
      {enabled && <p>{text.browserAccessSetup}</p>}
      {enabled && <button type="button" className="button" onClick={() => void window.desktop.openBrowserExtension().catch(() => setError(text.browserStoreProblem))}>{text.browserExtension}</button>}
      {error && <p role="alert" className="connector-problem">{error}</p>}
    </div>}
  </>;
}
