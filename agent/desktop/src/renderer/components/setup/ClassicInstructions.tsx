import { useEffect, useId, useState } from "react";
import { Button, SettingsRow, SettingsSection } from "../../ui/index.js";
import { useT } from "../../crew/locales/use-locale.js";

const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** Settings > Personalization (classic): "Your instructions", which every chat runs with. Imported instruction files land here. */
export function ClassicInstructions() {
  const t = useT();
  const id = useId();
  const [saved, setSaved] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [line, setLine] = useState("");
  useEffect(() => { void window.desktop.setup.instructions().then((value) => { setSaved(value); setText(value); }, (error) => setLine(messageOf(error))); }, []);
  async function save() {
    try { const value = await window.desktop.setup.instructions(text); setSaved(value); setText(value); setLine(t("setup.instructions.saved")); }
    catch (error) { setLine(messageOf(error)); }
  }
  // The page already carries the "Personalization" heading: the section has none of its own.
  return <SettingsSection>
    <SettingsRow title={t("setup.instructions.title")} controlId={id} stack description={line || undefined}>
      <textarea id={id} className="setup-instructions" value={text} disabled={saved === null} placeholder={t("setup.instructions.placeholder")}
        onChange={(event) => { setText(event.target.value); setLine(""); }} />
      <div className="mt-2 flex justify-end"><Button size="sm" variant="primary" disabled={saved === null || text === saved} onClick={() => void save()}>{t("setup.instructions.save")}</Button></div>
    </SettingsRow>
  </SettingsSection>;
}
