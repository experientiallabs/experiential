import { appendFile, mkdir } from "node:fs/promises";
import { join } from "node:path";
import { translate, type LocaleCode } from "../renderer/crew/locales/index.js";

/** What the person chose on the startup error: start again, look at the log, or leave. */
export type StartupChoice = "retry" | "logs" | "quit";

/** The folder that holds the startup log, under the app's data folder. */
export const logsFolder = (userData: string) => join(userData, "logs");
export const STARTUP_LOG = "startup.log";

/**
 * Adds one line for a failed start to `<data>/logs/startup.log` and returns that file's path. The
 * message is the app's own error text (never message content); a log that cannot be written is
 * skipped, so the dialog still shows.
 */
export async function recordStartupFailure(userData: string, message: string, at = new Date()): Promise<string> {
  const folder = logsFolder(userData);
  const file = join(folder, STARTUP_LOG);
  try {
    await mkdir(folder, { recursive: true, mode: 0o700 });
    await appendFile(file, `${at.toISOString()} could not start: ${message.replace(/[\r\n]+/g, " ").slice(0, 2000)}\n`, { mode: 0o600 });
  } catch {
    // The dialog still offers the folder.
  }
  return file;
}

/**
 * The startup error dialog in the person's language: Try again (the default), Open logs and Quit.
 * `choice` maps the dialog's answer back to what to do.
 */
export function startupFailureDialog(locale: LocaleCode, appTitle: string, message: string): {
  options: { type: "error"; title: string; message: string; detail: string; buttons: string[]; defaultId: number; cancelId: number; noLink: boolean };
  choice(response: number): StartupChoice;
} {
  const text = (key: string, vars?: Record<string, string>) => translate(locale, key, vars);
  const order: StartupChoice[] = ["retry", "logs", "quit"];
  return {
    options: {
      type: "error", title: appTitle, noLink: true,
      message: text("shell2.startup.title", { name: appTitle }),
      detail: message,
      buttons: [text("shell2.startup.retry"), text("shell2.startup.logs"), text("shell2.startup.quit")],
      defaultId: 0, cancelId: 2,
    },
    choice: (response) => order[response] ?? "quit",
  };
}
