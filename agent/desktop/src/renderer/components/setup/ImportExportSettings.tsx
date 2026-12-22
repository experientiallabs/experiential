import { useId, useState, useSyncExternalStore } from "react";
import { Button, SettingsRow, SettingsSection, Switch } from "../../ui/index.js";
import { useT } from "../../crew/locales/use-locale.js";

/** Which setup screen is open, from anywhere: Settings, the File menu, the command palette, the first run. */
type SetupRequest = { fresh: boolean } | null;
let request: SetupRequest = null;
const listeners = new Set<() => void>();
export function openSetup(fresh = false): void { request = { fresh }; for (const listener of listeners) listener(); }
export function closeSetup(): void { request = null; for (const listener of listeners) listener(); }
export function useSetupRequest(): SetupRequest {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, () => request);
}

const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** Writes everything (or one bot) to a setup file the person picks; the line to show, or null when cancelled. */
export async function exportSetup(options: { memory: boolean; botId?: string }, t: (key: string, vars?: Record<string, string | number>) => string): Promise<{ ok: boolean; line: string } | null> {
  try {
    const done = await window.desktop.setup.exportSetup(options);
    return done ? { ok: true, line: t("setup.settings.saved", { path: done.path }) } : null;
  } catch (error) { return { ok: false, line: messageOf(error) }; }
}

/** Settings > Import and export: bring a setup in, export everything (memory on by default), and (classic) start the first-run screen again. */
export function ImportExportSettings({ memory: offersMemory, restart }: { memory: boolean; restart: boolean }) {
  const t = useT();
  const memoryId = useId();
  const [memory, setMemory] = useState(true);
  const [line, setLine] = useState("");
  const [busy, setBusy] = useState(false);
  async function exportAll() {
    setBusy(true);
    setLine((await exportSetup({ memory: offersMemory && memory }, t))?.line ?? "");
    setBusy(false);
  }
  return <SettingsSection title={t("setup.section")}>
    <SettingsRow title={t("setup.settings.import")}><Button size="sm" onClick={() => openSetup(false)} data-action="setup-import">{t("setup.settings.importButton")}</Button></SettingsRow>
    <SettingsRow title={t("setup.settings.export")} description={line || undefined}>
      <Button size="sm" disabled={busy} onClick={() => void exportAll()} data-action="setup-export">{t("setup.settings.exportButton")}</Button>
    </SettingsRow>
    {offersMemory && <SettingsRow title={t("setup.settings.memory")} controlId={memoryId}><Switch id={memoryId} checked={memory} onChange={(event) => setMemory(event.target.checked)} /></SettingsRow>}
    {restart && <SettingsRow title={t("setup.settings.restart")}><Button size="sm" onClick={() => openSetup(true)} data-action="setup-restart">{t("setup.settings.restartButton")}</Button></SettingsRow>}
  </SettingsSection>;
}
