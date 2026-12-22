import { useState } from "react";
import type { ComputerOverview } from "../../../main/crew/computer/api.js";
import { Button } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { computerApi } from "./state.js";

const screenKeys = { granted: "browser.screen.permission.allowed", denied: "browser.screen.permission.notGranted", "not-determined": "browser.screen.permission.notGranted", restricted: "browser.screen.permission.restricted", unknown: "browser.screen.permission.unknown" } as const;

/** The two macOS permissions computer use needs, each with the way to grant it. Fails closed: anything but granted is missing. */
export function PermissionRows({ overview, changed, dismiss }: { overview: ComputerOverview; changed: (next: ComputerOverview) => void; dismiss?: () => void }) {
  const t = useT();
  const [problem, setProblem] = useState("");
  const [asked, setAsked] = useState(false);
  const { permissions } = overview;
  if (!permissions.supported) return <p className="screen-note" role="note">{permissions.problem ?? t("browser.screen.permission.unsupported")}</p>;
  async function request(kind: "screen" | "accessibility") {
    setProblem("");
    try { changed(await computerApi.requestAccess(kind)); setAsked(true); } catch (error) { console.warn("[computer] permission request failed", error); setProblem((error as Error).message); }
  }
  if (overview.platform === "linux" && permissions.screen === "granted" && permissions.accessibility) return <p className="screen-note" role="note">{t("browser.screen.permission.linuxReady")}</p>;
  const rows = [
    { kind: "screen" as const, title: t("browser.screen.permission.screenRecording"), state: t(screenKeys[permissions.screen]), ok: permissions.screen === "granted" },
    { kind: "accessibility" as const, title: t("browser.screen.permission.accessibility"), state: permissions.accessibility ? t("browser.screen.permission.allowed") : t("browser.screen.permission.notGranted"), ok: permissions.accessibility },
  ];
  return <div className="screen-permissions" role="group" aria-label={t("browser.screen.settings.permissions")}>
    {rows.map((row) => <div className="screen-permission" key={row.kind} data-ok={row.ok || undefined}>
      <span className="min-w-0 flex-1"><span className="screen-permission-title">{row.title}</span><span className="screen-permission-state">{row.state}</span></span>
      {!row.ok && <Button size="sm" onClick={() => void request(row.kind)}>{t("browser.screen.permission.open")}</Button>}
    </div>)}
    {asked && permissions.screen !== "granted" && <button type="button" className="screen-link" onClick={() => void computerApi.relaunch()}>{t("browser.screen.permission.relaunch")}</button>}
    {/* After granting in System Settings, Retry reads them again; Not now puts this away for the session. */}
    <div className="screen-actions">
      <Button size="sm" onClick={() => void computerApi.overview().then(changed, (error: Error) => setProblem(error.message))}>{t("computer.permission.retry")}</Button>
      {dismiss && <Button size="sm" variant="ghost" onClick={dismiss}>{t("computer.permission.notNow")}</Button>}
    </div>
    <details className="screen-details">
      <summary>{t("computer.permission.detail")}</summary>
      <p className="screen-note">{t("computer.permission.driver", { driver: overview.driver })}</p>
      {permissions.problem && <p className="screen-note" role="note">{permissions.problem}</p>}
      {permissions.detail && <p className="screen-note">{permissions.detail}</p>}
    </details>
    {problem && <p role="alert" className="text-xs text-danger">{t("computer.permission.failed")}</p>}
  </div>;
}
