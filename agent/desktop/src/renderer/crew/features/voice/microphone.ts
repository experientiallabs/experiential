import { useEffect, useState } from "react";
import { requestChat } from "../../chat/commands-bus.js";
import { t } from "../../locales/use-locale.js";
import { currentSettings, loadSettings } from "./api.js";

/** The key of the one "chosen microphone is missing" toast. */
const FALLBACK_TOAST = "voice-microphone-fallback";

/**
 * Opens the microphone chosen in Settings > Voice and media, else the system default. A chosen
 * microphone that is no longer connected records from the default and says so once per recording.
 */
export async function openMicrophone(audio: MediaTrackConstraints): Promise<MediaStream> {
  await loadSettings();
  const chosen = currentSettings().microphone;
  if (chosen) {
    const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
    if (devices.some((device) => device.kind === "audioinput" && device.deviceId === chosen)) {
      return navigator.mediaDevices.getUserMedia({ audio: { ...audio, deviceId: { exact: chosen } } });
    }
    requestChat({ type: "toast", text: t("voice.mic.fallback"), key: FALLBACK_TOAST });
  }
  return navigator.mediaDevices.getUserMedia({ audio });
}

/** This computer's microphones, kept fresh as they are plugged in and out. Names show once access was granted. */
export function useMicrophones(): MediaDeviceInfo[] | null {
  const [devices, setDevices] = useState<MediaDeviceInfo[] | null>(null);
  useEffect(() => {
    let live = true;
    const read = () => void navigator.mediaDevices.enumerateDevices().then((list) => {
      // "default" and "communications" are the system's aliases of a real device; the System default row stands for them.
      if (live) setDevices(list.filter((device) => device.kind === "audioinput" && device.deviceId && device.deviceId !== "default" && device.deviceId !== "communications"));
    }, () => { if (live) setDevices([]); });
    read();
    navigator.mediaDevices.addEventListener("devicechange", read);
    return () => { live = false; navigator.mediaDevices.removeEventListener("devicechange", read); };
  }, []);
  return devices;
}
