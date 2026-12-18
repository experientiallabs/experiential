import { useState } from "react";
import type { ComputerOverview } from "../../../main/crew/computer/api.js";
import { computerApi } from "./state.js";

const screenWords = { granted: "Allowed", denied: "Not granted", "not-determined": "Not granted", restricted: "Blocked by your organization", unknown: "Unknown" } as const;

/** The two macOS permissions computer use needs, each with the way to grant it. Fails closed: anything but granted is missing. */
export function PermissionRows({ overview, changed }: { overview: ComputerOverview; changed: (next: ComputerOverview) => void }) {
  const [problem, setProblem] = useState("");
  const [asked, setAsked] = useState(false);
  const { permissions } = overview;
  if (!permissions.supported) return <p className="screen-note" role="note">{permissions.problem ?? "Computer use works on macOS and Linux (X11). This computer can still use a private sandbox."}</p>;
  async function request(kind: "screen" | "accessibility") {
    setProblem("");
    try { changed(await computerApi.requestAccess(kind)); setAsked(true); } catch (error) { setProblem((error as Error).message); }
  }
  if (overview.platform === "linux" && permissions.screen === "granted" && permissions.accessibility) return <p className="screen-note" role="note">Ready for approved bot actions.</p>;
  const rows = [
    { kind: "screen" as const, title: "Screen Recording", state: screenWords[permissions.screen], ok: permissions.screen === "granted" },
    { kind: "accessibility" as const, title: "Accessibility", state: permissions.accessibility ? "Allowed" : "Not granted", ok: permissions.accessibility },
  ];
  return <div className="screen-permissions" role="group" aria-label="Permissions">
    {rows.map((row) => <div className="screen-permission" key={row.kind} data-ok={row.ok || undefined}>
      <span className="min-w-0 flex-1"><span className="block text-[12px] font-medium">{row.title}</span><span className="block text-[11px] text-muted">{row.state}</span></span>
      {!row.ok && <button type="button" className="button" onClick={() => void request(row.kind)}>Open System Settings</button>}
    </div>)}
    {permissions.problem && <p className="screen-note" role="note">{permissions.problem}</p>}
    {asked && permissions.screen !== "granted" && <button type="button" className="screen-link" onClick={() => void computerApi.relaunch()}>Relaunch the app after allowing Screen Recording</button>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
