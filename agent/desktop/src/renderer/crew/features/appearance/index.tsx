// Crew's appearance renderer module: themes and chat display, the app menu's commands and find.
import { t } from "../../locales/use-locale.js";
import { overlays } from "../../slots/overlays.js";
import { settingsSections } from "../../slots/settings.js";
import { applyAppearance, cachedAppearance } from "./apply.js";
import { AppearanceBridge } from "./bridge.js";
import { AppearanceSettings } from "./settings.js";

// Paint with the last known settings before React renders; the bridge confirms them from the host.
const cached = cachedAppearance();
if (cached) applyAppearance(cached);

settingsSections.register({ id: "appearance", order: 9, get label() { return t("appearance.section"); }, render: () => <AppearanceSettings /> });
overlays.register({ id: "appearance-bridge", order: 2, render: (view) => <AppearanceBridge view={view} /> });
