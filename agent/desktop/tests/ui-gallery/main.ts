// The ui gallery's Electron entry: the app's headless mode (no visible window, no Dock icon, no focus),
// then one off-screen window on the gallery page. Bundled and launched only by tests/ui-gallery.spec.ts.
import "../../src/main/desktop-headless.js";
import { app, BrowserWindow } from "electron";
import { join } from "node:path";

const page = process.env.EXP_UI_GALLERY_PAGE;
if (!page) throw new Error("EXP_UI_GALLERY_PAGE names the gallery page.");
void app.whenReady().then(() => {
  const window = new BrowserWindow({ width: 1200, height: 900, show: false, webPreferences: { sandbox: true } });
  void window.loadFile(join(page));
});
app.on("window-all-closed", () => app.quit());
