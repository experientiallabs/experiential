// Crew's appearance renderer module: themes and chat display, and the app menu's commands (through the shortcut registry).
import { crewMenuAccelerators } from "../../../../crew-shortcut-accelerators.js";
import { t } from "../../locales/use-locale.js";
import { caps, letter, mod, registerCrewShortcut } from "../../palette/shortcuts.js";
import { overlays } from "../../slots/overlays.js";
import { settingsSections } from "../../slots/settings.js";
import { applyAppearance, cachedAppearance } from "./apply.js";
import { AppearanceBridge } from "./bridge.js";
import { AppearanceSettings } from "./settings.js";
import { WindowBar } from "./window-bar.js";

// Paint with the last known settings before React renders; the bridge confirms them from the host.
const cached = cachedAppearance();
if (cached) applyAppearance(cached);

settingsSections.register({ id: "appearance", order: 9, get label() { return t("appearance.section"); }, render: () => <AppearanceSettings /> });
// The app menu's New channel, in the window's one shortcut registry beside New bot.
registerCrewShortcut({ id: "new-channel", group: "Chats", label: "appearance.menu.newChannel", keys: caps(["Mod", "Alt", "N"]),
  accelerator: crewMenuAccelerators["new-channel"], matches: (event, mac) => mod(event, mac, false, true) && letter(event, "n"),
  run: ({ shell }) => { shell.newChannel(); return true; } });
overlays.register({ id: "appearance-bridge", order: 2, render: (view) => <AppearanceBridge view={view} /> });
overlays.register({ id: "appearance-window-bar", order: 3, render: (view) => <WindowBar key="appearance-window-bar" view={view} /> });
