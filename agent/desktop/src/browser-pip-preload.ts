import { contextBridge, ipcRenderer } from "electron";

// The floating browser window's only bridge: it receives pictures and a status line, and sends one of a
// few actions the main process checks (`parsePipAction`). No Node or Electron object reaches the page.
const CHANNEL = "crew-browser-pip";
contextBridge.exposeInMainWorld("pip", {
  onFrame: (listener: (frame: { data: string; width: number; height: number }) => void) => {
    ipcRenderer.on(`${CHANNEL}:frame`, (_event, frame: { data: string; width: number; height: number }) => listener({ data: frame.data, width: frame.width, height: frame.height }));
  },
  onState: (listener: (view: unknown) => void) => {
    ipcRenderer.on(`${CHANNEL}:state`, (_event, view: unknown) => listener(view));
  },
  send: (action: unknown) => ipcRenderer.send(CHANNEL, action),
});
