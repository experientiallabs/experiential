import { useEffect, useState } from "react";

export function BrowserAccessSetting() {
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let mounted = true;
    void window.desktop.browserAccess().then(
      (value) => { if (mounted) setEnabled(value); },
      () => { if (mounted) setError("Could not read the browser setting."); },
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
      setError("Could not save the browser setting. Try again.");
    } finally {
      setSaving(false);
    }
  }

  return <>
    <label className="flex cursor-pointer items-center justify-between gap-4">
      <span className="text-[13px] font-semibold">Browser access</span>
      <input type="checkbox" role="switch" aria-describedby="browser-access-description"
        className="browser-access-switch" checked={enabled === true} disabled={enabled === null || saving}
        onChange={(event) => void change(event.target.checked)} />
    </label>
    <p id="browser-access-description" className="mt-1 text-xs text-muted">Let a chat ask to use and open tabs in your Chrome window. You can use them together.</p>
    {enabled && <p className="mt-2 select-text text-xs text-muted">In Chrome, open <code>chrome://inspect/#remote-debugging</code> and enable <strong>Allow remote debugging for this browser instance</strong>. Chrome asks for permission when a chat connects.</p>}
    {error && <p role="alert" className="mt-2 text-xs text-danger">{error}</p>}
  </>;
}
