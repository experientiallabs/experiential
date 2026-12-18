import { contextBridge, ipcRenderer } from "electron";

/**
 * The show-and-tell recorder window's one bridge: it asks what to record, hands over the recorded
 * bytes and says when it is done. The window has no other access to the app.
 */
contextBridge.exposeInMainWorld("recorder", {
  config: (): Promise<{ sourceId: string | null; narration: boolean; synthetic: boolean }> => ipcRenderer.invoke("exp-recorder:config"),
  chunk: (kind: "video" | "audio", data: ArrayBuffer) => ipcRenderer.send("exp-recorder:chunk", kind, new Uint8Array(data)),
  ready: () => ipcRenderer.send("exp-recorder:ready"),
  finished: () => ipcRenderer.send("exp-recorder:finished"),
  failed: (message: string) => ipcRenderer.send("exp-recorder:failed", String(message).slice(0, 300)),
  onStop: (listener: () => void) => { ipcRenderer.on("exp-recorder:stop", () => listener()); },
});
