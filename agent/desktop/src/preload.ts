import { contextBridge, ipcRenderer } from "electron";
import type { DesktopApi, DesktopEvent } from "./shared.js";

const api: DesktopApi = {
  appearance: (preference) => ipcRenderer.invoke("desktop:appearance", preference),
  state: (refreshConnection = false) => ipcRenderer.invoke("desktop:state", refreshConnection),
  accountUsage: () => ipcRenderer.invoke("desktop:account-usage"),
  openCredits: () => ipcRenderer.invoke("desktop:open-credits"),
  modelCatalog: () => ipcRenderer.invoke("desktop:model-catalog"),
  login: () => ipcRenderer.invoke("desktop:login"),
  cancelLogin: () => ipcRenderer.invoke("desktop:cancel-login"),
  chooseWorkspace: () => ipcRenderer.invoke("desktop:choose-workspace"),
  newConversation: (project, selection) => ipcRenderer.invoke("desktop:new-conversation", project, selection),
  setArchived: (id, archived) => ipcRenderer.invoke("desktop:set-archived", id, archived),
  deleteConversation: (id) => ipcRenderer.invoke("desktop:delete-conversation", id),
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
