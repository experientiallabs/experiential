import { contextBridge, ipcRenderer } from "electron";
import { CREW_FEATURE_ID, CREW_HANDLER_NAME } from "./crew-types.js";
import type { DesktopApi, DesktopEvent } from "./shared.js";

const api: DesktopApi = {
  connectors: () => ipcRenderer.invoke("desktop:connectors"),
  connect: (id, clientId) => ipcRenderer.invoke("desktop:connector-connect", id, clientId),
  addConnector: (name, url) => ipcRenderer.invoke("desktop:connector-add", name, url),
  cancelConnect: id => ipcRenderer.invoke("desktop:connector-cancel", id),
  disconnect: id => ipcRenderer.invoke("desktop:connector-disconnect", id),
  toolReviews: () => ipcRenderer.invoke("desktop:tool-reviews"),
  decideTool: (id, decision) => ipcRenderer.invoke("desktop:tool-decide", id, decision),
  appearance: (preference) => ipcRenderer.invoke("desktop:appearance", preference),
  browserAccess: (enabled) => ipcRenderer.invoke("desktop:browser-access", enabled),
  takeBrowserControl: (id) => ipcRenderer.invoke("desktop:take-browser-control", id),
  state: (refreshConnection = false) => ipcRenderer.invoke("desktop:state", refreshConnection),
  accountUsage: () => ipcRenderer.invoke("desktop:account-usage"),
  openBrowserExtension: () => ipcRenderer.invoke("desktop:open-browser-extension"),
  openCredits: () => ipcRenderer.invoke("desktop:open-credits"),
  about: () => ipcRenderer.invoke("desktop:about"),
  openNotices: () => ipcRenderer.invoke("desktop:open-notices"),
  login: () => ipcRenderer.invoke("desktop:login"),
  cancelLogin: () => ipcRenderer.invoke("desktop:cancel-login"),
  chooseWorkspace: () => ipcRenderer.invoke("desktop:choose-workspace"),
  forkConversation: (id) => ipcRenderer.invoke("desktop:fork-conversation", id),
  refreshConnectors: (id) => ipcRenderer.invoke("desktop:refresh-connectors", id),
  moveConversation: (id, targetId, edge) => ipcRenderer.invoke("desktop:move-conversation", id, targetId, edge),
  setArchived: (id, archived) => ipcRenderer.invoke("desktop:set-archived", id, archived),
  deleteConversation: (id) => ipcRenderer.invoke("desktop:delete-conversation", id),
  history: (id) => ipcRenderer.invoke("desktop:history", id),
  skills: (id) => ipcRenderer.invoke("desktop:skills", id),
  readSkill: (id, skill) => ipcRenderer.invoke("desktop:read-skill", id, skill),
  saveSkill: (id, scope, draft, create) => ipcRenderer.invoke("desktop:save-skill", id, scope, draft, create),
  removeSkill: (id, skill) => ipcRenderer.invoke("desktop:remove-skill", id, skill),
  importSkill: () => ipcRenderer.invoke("desktop:import-skill"),
  send: (target, prompt, model, skill) => ipcRenderer.invoke("desktop:send", target, prompt, model, skill),
  stop: (id) => ipcRenderer.invoke("desktop:stop", id),
  preview: (id, path) => ipcRenderer.invoke("desktop:preview", id, path),
  reveal: (id, path) => ipcRenderer.invoke("desktop:reveal", id, path),
  copyText: (text) => ipcRenderer.invoke("desktop:copy-text", text),
  crew: {
    roster: () => ipcRenderer.invoke("desktop:crew-roster"),
    saveBot: (id, draft) => ipcRenderer.invoke("desktop:crew-save-bot", id, draft),
    duplicateBot: (id) => ipcRenderer.invoke("desktop:crew-duplicate-bot", id),
    removeBot: (id) => ipcRenderer.invoke("desktop:crew-remove-bot", id),
    saveChannel: (id, draft) => ipcRenderer.invoke("desktop:crew-save-channel", id, draft),
    removeChannel: (id) => ipcRenderer.invoke("desktop:crew-remove-channel", id),
    setFlags: (chat, flags) => ipcRenderer.invoke("desktop:crew-set-flags", chat, flags),
    markRead: (chat) => ipcRenderer.invoke("desktop:crew-mark-read", chat),
    speakers: (id) => ipcRenderer.invoke("desktop:crew-speakers", id),
    setConnectors: (botId, connectors) => ipcRenderer.invoke("desktop:crew-set-connectors", botId, connectors),
    send: (chat, prompt, skill) => ipcRenderer.invoke("desktop:crew-send", chat, prompt, skill),
    patchBot: (id, patch) => ipcRenderer.invoke("desktop:crew-patch-bot", id, patch),
    restoreBot: (id) => ipcRenderer.invoke("desktop:crew-restore-bot", id),
    archiveBot: (id, archived) => ipcRenderer.invoke("desktop:crew-archive-bot", id, archived),
    pauseAll: (paused) => ipcRenderer.invoke("desktop:crew-pause-all", paused),
    move: (move) => ipcRenderer.invoke("desktop:crew-move", move),
    newThread: (botId, folder) => ipcRenderer.invoke("desktop:crew-new-thread", botId, folder),
    renameThread: (chat, title) => ipcRenderer.invoke("desktop:crew-rename-thread", chat, title),
    setMainThread: (chat) => ipcRenderer.invoke("desktop:crew-set-main-thread", chat),
    archiveThread: (chat, archived) => ipcRenderer.invoke("desktop:crew-archive-thread", chat, archived),
    deleteThread: (chat) => ipcRenderer.invoke("desktop:crew-delete-thread", chat),
    settings: () => ipcRenderer.invoke("desktop:crew-settings"),
    saveSettings: (settings) => ipcRenderer.invoke("desktop:crew-save-settings", settings),
    queue: () => ipcRenderer.invoke("desktop:crew-queue"),
    cancelQueued: (id) => ipcRenderer.invoke("desktop:crew-cancel-queued", id),
    steerQueued: (id) => ipcRenderer.invoke("desktop:crew-steer-queued", id),
    retryQueued: (id) => ipcRenderer.invoke("desktop:crew-retry-queued", id),
    stopBot: (id) => ipcRenderer.invoke("desktop:crew-stop-bot", id),
    // One generic door for every feature, so preload never changes per feature. The host registers
    // only the handlers its features declared; any other channel is refused there.
    invoke: (feature, name, ...args) => {
      if (!CREW_FEATURE_ID.test(feature) || !CREW_HANDLER_NAME.test(name)) return Promise.reject(new Error("Unknown Crew feature action."));
      return ipcRenderer.invoke(`desktop:crew-${feature}:${name}`, ...args);
    },
  },
  onEvent: (callback) => {
    const listener = (_event: Electron.IpcRendererEvent, value: DesktopEvent) => callback(value);
    ipcRenderer.on("desktop:event", listener);
    return () => ipcRenderer.removeListener("desktop:event", listener);
  },
};
contextBridge.exposeInMainWorld("desktop", api);
