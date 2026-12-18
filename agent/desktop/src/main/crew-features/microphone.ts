import { app, shell, systemPreferences } from "electron";

export type MicrophoneStatus = "granted" | "denied" | "restricted" | "not-determined" | "unknown";

/** Tests feed Chromium a recorded clip instead of a microphone; no system prompt is involved. */
const fakeDevice = () => app.commandLine.hasSwitch("use-fake-device-for-media-stream");

/** Whether this Mac lets the app record from the microphone (always granted elsewhere). */
export function microphoneStatus(): MicrophoneStatus {
  if (fakeDevice() || process.platform !== "darwin") return "granted";
  return systemPreferences.getMediaAccessStatus("microphone") as MicrophoneStatus;
}

/**
 * Asks macOS for the microphone the first time (the system prompt names the app), and answers
 * whether recording may start. A denied or restricted grant stays denied until the user changes
 * it in System Settings.
 */
export async function requestMicrophone(): Promise<boolean> {
  const status = microphoneStatus();
  if (status === "granted") return true;
  if (status !== "not-determined") return false;
  return systemPreferences.askForMediaAccess("microphone");
}

/** Opens System Settings at Privacy and Security > Microphone. */
export async function openMicrophoneSettings(): Promise<void> {
  if (process.platform === "darwin") await shell.openExternal("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone");
}

/** The permission request the app window may make: audio capture only, never the camera or screen. */
export function audioOnly(permission: string, details: unknown): boolean {
  if (permission !== "media") return false;
  const types = (details as { mediaTypes?: unknown } | undefined)?.mediaTypes;
  return Array.isArray(types) && types.length > 0 && types.every((type) => type === "audio");
}
