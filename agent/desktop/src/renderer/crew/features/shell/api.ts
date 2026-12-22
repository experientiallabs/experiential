import { useCallback, useEffect, useState } from "react";
import type { ShellApi, ShellStatus } from "../../../../main/crew-features/shell/index.js";
import { currentLocale } from "../../locales/use-locale.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";

export const shell = crewFeature<ShellApi>("shell");
export const SHELL = "shell";

/** Host errors arrive wrapped by Electron's invoke; keep the message. */
export const problemOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

let last: ShellStatus | null = null;
/** The status the window read last, for menus drawn outside React state. */
export function lastShellStatus(): ShellStatus | null { return last; }

/** The shell's status, read again whenever the host says it changed. */
export function useShellStatus(): { status: ShellStatus | null; reload: () => void; failed: boolean } {
  const [status, setStatus] = useState<ShellStatus | null>(null);
  const [failed, setFailed] = useState(false);
  const reload = useCallback(() => { void shell.status().then((next) => { last = next; setStatus(next); setFailed(false); }, () => setFailed(true)); }, []);
  useEffect(reload, [reload]);
  useCrewFeatureEvent(SHELL, "changed", reload);
  // A run starting or ending changes spend and holds too.
  useEffect(() => window.desktop.onEvent((event) => { if (event.type === "state" || event.type === "crew-roster") reload(); }), [reload]);
  return { status, reload, failed };
}

/** Credits as people read them: the ui layer's one formatter. */
export { formatCredits } from "../../../ui/index.js";
export function formatTime(at: number): string {
  const locale = currentLocale() === "pt-br" ? "pt-BR" : currentLocale();
  const date = new Date(at), now = new Date();
  return date.toDateString() === now.toDateString()
    ? new Intl.DateTimeFormat(locale, { hour: "numeric", minute: "2-digit" }).format(date)
    : new Intl.DateTimeFormat(locale, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(date);
}
