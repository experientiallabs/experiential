import { BrowserWindow, desktopCapturer, ipcMain, session, type IpcMainEvent, type IpcMainInvokeEvent } from "electron";
import { join } from "node:path";
import { requestMicrophone } from "../../crew-features/microphone.js";
import type { ScreenRecording } from "./platform.js";
import { RECORDER_PAGE } from "./recorder-page.js";

interface Active {
  window: BrowserWindow;
  config: { sourceId: string | null; narration: boolean; synthetic: boolean };
  video: Buffer[];
  audio: Buffer[];
  ready: () => void;
  failed: (error: Error) => void;
  finished: () => void;
}
let active: Active | null = null;
let registered = false;
const from = (event: IpcMainEvent | IpcMainInvokeEvent) => active && event.sender === active.window.webContents ? active : null;

/** The recorder window's channels, answered only for the recorder window. */
function register(): void {
  if (registered) return;
  registered = true;
  ipcMain.handle("exp-recorder:config", (event) => { const current = from(event); if (!current) throw new Error("Not the recorder."); return current.config; });
  ipcMain.on("exp-recorder:chunk", (event, kind: unknown, data: unknown) => {
    const current = from(event);
    if (!current || !(data instanceof Uint8Array)) return;
    (kind === "audio" ? current.audio : current.video).push(Buffer.from(data));
  });
  ipcMain.on("exp-recorder:ready", (event) => from(event)?.ready());
  ipcMain.on("exp-recorder:finished", (event) => from(event)?.finished());
  ipcMain.on("exp-recorder:failed", (event, message: unknown) => from(event)?.failed(new Error(`Recording stopped: ${String(message)}`)));
}

/**
 * Records the screen (and the microphone, for narration) in a hidden, sandboxed window with its
 * own session that may use media and nothing else. `synthetic` records a drawn picture and a tone
 * instead (tests). One recording at a time.
 */
export async function recordScreen(options: { displayId?: string; narration: boolean; synthetic: boolean }): Promise<ScreenRecording> {
  if (active) throw new Error("A recording is already running.");
  register();
  // The one microphone grant voice uses too (crew-features/microphone.ts): asked once, then remembered by macOS.
  if (options.narration && !options.synthetic && !await requestMicrophone()) throw new Error("Allow the microphone for exp-code in System Settings to narrate.");
  let sourceId: string | null = null;
  if (!options.synthetic) {
    const sources = await desktopCapturer.getSources({ types: ["screen"], thumbnailSize: { width: 1, height: 1 } });
    sourceId = (sources.find((source) => source.display_id === options.displayId) ?? sources[0])?.id ?? null;
    if (!sourceId) throw new Error("macOS returned no screen to record. Check Screen Recording in System Settings.");
  }
  const recorderSession = session.fromPartition(`exp-crew-recorder-${Date.now()}`, { cache: false });
  const window = new BrowserWindow({ show: false, width: 320, height: 200, skipTaskbar: true,
    webPreferences: { session: recorderSession, preload: join(__dirname, "recorder-preload.cjs"), sandbox: true, contextIsolation: true, nodeIntegration: false, backgroundThrottling: false } });
  recorderSession.setPermissionRequestHandler((contents, permission, callback) => callback(contents === window.webContents && permission === "media"));
  recorderSession.setPermissionCheckHandler((contents, permission) => contents === window.webContents && permission === "media");
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.on("will-navigate", (event) => event.preventDefault());
  let finished!: () => void;
  const done = new Promise<void>((resolve) => { finished = resolve; });
  const started = new Promise<void>((resolve, reject) => {
    active = { window, config: { sourceId, narration: options.narration, synthetic: options.synthetic }, video: [], audio: [], ready: resolve, failed: reject, finished };
  });
  const current = active!;
  try {
    await window.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(RECORDER_PAGE)}`);
    await Promise.race([started, new Promise((_, reject) => setTimeout(() => reject(new Error("The recorder did not start.")), 15_000))]);
  } catch (error) {
    active = null;
    if (!window.isDestroyed()) window.destroy();
    throw error;
  }
  return {
    async stop() {
      if (!window.isDestroyed()) window.webContents.send("exp-recorder:stop");
      await Promise.race([done, new Promise((resolve) => setTimeout(resolve, 10_000))]);
      active = null;
      if (!window.isDestroyed()) window.destroy();
      return { video: Buffer.concat(current.video), audio: current.audio.length ? Buffer.concat(current.audio) : null };
    },
  };
}
