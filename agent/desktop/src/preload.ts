import { contextBridge, ipcRenderer } from "electron";
import type { DesktopApi, DesktopEvent } from "./shared.js";

const api: DesktopApi = {
  shell: () => ipcRenderer.invoke("desktop:shell"),
  navigate: (destination) => ipcRenderer.invoke("desktop:navigate", destination),
  retryPlatform: () => ipcRenderer.invoke("desktop:retry-platform"),
  back: () => ipcRenderer.invoke("desktop:back"),
  logout: () => ipcRenderer.invoke("desktop:logout"),
  importConversations: () => ipcRenderer.invoke("desktop:import-conversations"),
  state: (refreshConnection = false) => ipcRenderer.invoke("desktop:state", refreshConnection),
  login: (expected) => ipcRenderer.invoke("desktop:login", expected),
  chooseWorkspace: () => ipcRenderer.invoke("desktop:choose-workspace"),
  history: (id) => ipcRenderer.invoke("desktop:history", id),
  send: (id, prompt, model) => ipcRenderer.invoke("desktop:send", id, prompt, model),
  stop: () => ipcRenderer.invoke("desktop:stop"),
  preview: (id, path) => ipcRenderer.invoke("desktop:preview", id, path),
  reveal: (id, path) => ipcRenderer.invoke("desktop:reveal", id, path),
  copyText: (text) => ipcRenderer.invoke("desktop:copy-text", text),
  onEvent: (callback) => {
    const listener = (_event: Electron.IpcRendererEvent, value: DesktopEvent) => callback(value);
    ipcRenderer.on("desktop:event", listener);
    return () => ipcRenderer.removeListener("desktop:event", listener);
  },
};
contextBridge.exposeInMainWorld("desktop", api);
